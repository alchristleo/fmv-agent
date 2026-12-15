import random
from concurrent.futures import Future

import cv2
import numpy as np
import pytest

from fmv.brain import Action, CallFailed, Decision, NetworkDown, Option, Picker
from fmv.geometry import Point
from fmv.machine import Machine, State

A, B = Option("A", Point(.25, .75)), Option("B", Point(.75, .75))
SCENE = np.full((360, 640, 3), 90, np.uint8)
CHOICE = SCENE.copy()
for o in (A, B):
    x, y = int(o.at.x * 640), int(o.at.y * 360)
    CHOICE[y - 30:y + 30, x - 60:x + 60] = 230
    CHOICE[y - 8:y + 8, x - 30:x + 30:6] = 20
TWO = Decision("choice", (A, B), 0, "")


def kind(name):
    return Decision(name, (), None, "")


class Detector:
    score = 1.0
    points = (A.at, B.at)

    def observe(self, frame):
        return bool(frame[245, 160, 0] == 230)

    def embed(self, frame):
        return np.array([1.0, 0.0]) if self.observe(frame) else np.array([0.0, 1.0])

    def reset(self):
        pass

    def ignore(self, frame):
        pass


class Hands:
    def __init__(self, dry_run):
        self.dry_run, self.log, self.front = dry_run, [], True

    def ready(self, at): return self.front
    def click(self, at): self.log.append(("click", at))
    def keys(self, i): self.log.append(("keys", i))
    def qte(self, action): self.log.append(("qte", action))
    def show(self, f, at, label): self.log.append(("show", at))
    def alert(self, m): self.log.append(("alert", m))
    def save_rejected(self, f, k): self.log.append(("rejected", k))


class World:
    """Runs the machine on a fake clock. Each answer is (seconds it takes, result)."""

    def __init__(self, cfg, *answers, dry_run=False):
        self.now, self.answers, self.calls, self.open = 100.0, list(answers), [], []
        self.hands, self.frame = Hands(dry_run), CHOICE
        self.m = Machine(cfg, Detector(), self, Picker(cfg, random), self.hands, self)

    decide = None

    def submit(self, fn, frame, subtitles, deadline):
        f = Future()
        took, result = self.answers.pop(0)
        self.calls.append(self.now)
        self.open.append((self.now + took, f, result))
        return f

    def run(self, seconds, frame=None):
        if frame is not None:
            self.frame = frame
        end = self.now + seconds
        while self.now < end:
            for item in [i for i in self.open if i[0] <= self.now]:
                self.open.remove(item)
                f, r = item[1:]
                f.set_exception(r) if isinstance(r, Exception) else f.set_result(r)
            self.m.step(self.now, self.frame)
            self.now += 0.05

    def did(self, what):
        return [e for e in self.hands.log if e[0] == what]


def test_happy_path_goes_through_every_state(make_cfg):
    w = World(make_cfg(), (0.5, TWO))
    seen = [w.m.state]
    while w.did("click") == [] or w.m.state is not State.WATCHING:
        w.run(0.04, SCENE if w.did("click") else CHOICE)
        if w.m.state is not seen[-1]:
            seen.append(w.m.state)
    assert seen == [State.WATCHING, State.CANDIDATE, State.CONFIRMING, State.ACTING, State.VERIFYING,
                    State.COOLDOWN, State.WATCHING]
    assert w.did("click") == [("click", A.at)] and not w.did("keys")


def test_choice_gone_before_click_cancels(make_cfg):
    w = World(make_cfg(), (0.5, TWO))
    w.run(0.5)
    w.run(2, SCENE)
    assert not w.did("click") and w.m.state is State.COOLDOWN


def test_dead_click_uses_keyboard_then_pauses(make_cfg):
    w = World(make_cfg(), (0.1, TWO))
    w.run(6)
    assert [e[0] for e in w.hands.log] == ["click", "keys", "alert"]
    assert w.m.paused_until == float("inf")


def test_repeated_dead_input_is_reported_as_blocked(make_cfg):
    w = World(make_cfg(), (0.1, TWO), (0.1, TWO))
    w.run(6)
    w.m.resume()
    w.run(6)
    assert "blocking synthetic input" in w.did("alert")[1][1]


def test_window_not_in_front_never_clicks(make_cfg):
    w = World(make_cfg(), (0.1, TWO))
    w.hands.front = False
    w.run(2)
    assert not w.did("click")


def test_late_answer_skips_first_then_uses_remembered_layout(make_cfg):
    w = World(make_cfg(), (9, TWO), (0.1, TWO), (9, TWO))
    w.run(8)
    assert not w.did("click")
    while not w.did("click"):
        w.run(0.05)
    w.run(5, SCENE)
    w.run(3.3, CHOICE)
    assert w.did("click")[1] == ("click", A.at)


def test_fallback_needs_a_similar_screen(make_cfg):
    w = World(make_cfg(), (0.1, CallFailed("x")))
    w.run(2)
    assert not w.did("click") and w.m.state is State.COOLDOWN


def test_single_option_is_checked_again(make_cfg):
    one = Decision("choice", (A,), 0, "")
    w = World(make_cfg(), (0.2, one), (0.2, TWO))
    w.run(1.8)
    assert w.calls[1] - w.calls[0] >= 0.5 and len(w.did("click")) == 1
    w = World(make_cfg(), (0.2, one), (9, TWO))
    w.run(3.5)
    assert w.did("click") == [("click", A.at)]


def test_menu_is_never_clicked_and_not_asked_twice(make_cfg):
    w = World(make_cfg(), (0.1, Decision("menu", (A,), 0, "")))
    w.run(30)
    assert len(w.calls) == 1 and not w.did("click")


def test_menu_is_clicked_when_allowed(make_cfg):
    w = World(make_cfg(act_on_menu=True), (0.1, Decision("menu", (A, B), 1, "")))
    w.run(1)
    assert w.did("click") == [("click", B.at)]


def test_no_options_three_times_pauses(make_cfg):
    w = World(make_cfg(), *[(0.1, kind("dialogue"))] * 4)
    w.run(40)
    assert len(w.calls) == 3 and len(w.did("rejected")) == 3 and len(w.did("alert")) == 1


SWIPE = Action("swipe", Point(.5, .3), Point(.5, .7))
QTE = Decision("qte", (), None, "", SWIPE)


def test_quick_time_event_is_done_only_when_allowed(make_cfg):
    w = World(make_cfg(qte_actions=True), (0.1, QTE))
    w.run(1)
    assert w.did("qte") == [("qte", SWIPE)] and not w.did("click")
    w = World(make_cfg(), (0.1, QTE))
    w.run(1)
    assert not w.did("qte")


def test_quick_time_event_that_ended_is_not_acted_on(make_cfg):
    w = World(make_cfg(qte_actions=True), (1, QTE))
    w.run(0.8)
    w.run(1, SCENE)
    assert not w.did("qte")


def test_options_in_no_click_zones_are_ignored(make_cfg):
    w = World(make_cfg(no_click_zones=[[0, .5, .5, 1]]), (0.1, TWO), (0.1, TWO))
    w.run(2)
    assert w.did("click") == [("click", B.at)]


def test_gap_between_decisions(make_cfg):
    w = World(make_cfg(), *[(0.1, kind("other"))] * 3)
    w.run(12)
    assert all(b - a >= 3 for a, b in zip(w.calls, w.calls[1:]))


def test_network_loss_backs_off(make_cfg):
    w = World(make_cfg(), *[(0.1, NetworkDown())] * 5)
    w.run(45)
    gaps = [b - a for a, b in zip(w.calls, w.calls[1:])]
    assert gaps[0] > 6 and gaps[1] > 12 and gaps[2] > 24


def test_pause_drops_the_decision(make_cfg):
    w = World(make_cfg(), (1, TWO))
    w.run(0.8)
    w.m.pause(w.now + 10, "mouse")
    w.run(9)
    assert not w.did("click") and w.m.attempt is None


def test_dry_run_never_touches_the_game_and_asks_once(make_cfg):
    w = World(make_cfg(), (0.1, TWO), dry_run=True)
    w.run(30)
    assert [e[0] for e in w.hands.log] == ["show"] and len(w.calls) == 1


LOCKED = Option("A", A.at, False)


def test_locked_option_is_skipped_without_a_recheck(make_cfg):
    w = World(make_cfg(policy="first"), (0.1, Decision("choice", (LOCKED, B), 1, "")))
    w.run(1)
    assert len(w.calls) == 1 and w.did("click") == [("click", B.at)]


def test_all_locked_never_clicks_and_alerts(make_cfg):
    w = World(make_cfg(), *[(0.1, Decision("choice", (LOCKED,), None, ""))] * 4)
    w.run(40)
    assert not w.did("click") and len(w.did("alert")) == 1


def ring_frame(outer, at=(640, 300)):
    f = np.full((720, 1280, 3), 70, np.uint8)
    for radius, width in ((84, 3), (46, 3), (max(int(outer), 1), 3)):
        cv2.circle(f, at, radius, (255, 255, 255), width, cv2.LINE_AA)
    return f


def play_ring(w, shrink):
    """60 pixels per second from 140, so it crosses the band from 0.93 s to 1.57 s."""
    start = w.now
    while w.now < start + 2:
        before = len(w.hands.log)
        w.run(0.01, ring_frame(140 - 60 * (w.now - start) if shrink else 140))
        if len(w.hands.log) > before:
            return w.now - start
    return None


def test_closing_ring_is_clicked_inside_the_band_without_claude(make_cfg):
    w = World(make_cfg(qte_actions=True))
    assert 0.98 < play_ring(w, shrink=True) < 1.52
    at = w.did("qte")[0][1].at
    assert abs(at.x - .5) < .01 and abs(at.y - 300 / 720) < .01 and not w.calls


def test_ring_is_left_alone_when_fixed_or_not_allowed(make_cfg):
    assert play_ring(World(make_cfg(qte_actions=True)), shrink=False) is None
    assert play_ring(World(make_cfg()), shrink=True) is None
