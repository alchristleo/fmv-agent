"""Plays every branch of a chapter map that has not been seen yet: opens the scene before it, skips to the choice, and takes it."""
import argparse
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from agent import GameHands
from fmv import win
from fmv.brain import Budget, CallFailed, Claude, LimitReached, Picker
from fmv.capture import Capture
from fmv.chapter_map import Branch, ChapterMap, Templates, same_card
from fmv.config import load
from fmv.detector import Detector, Scene
from fmv.geometry import Point, to_screen
from fmv.machine import Attempt, Machine, State

QUIET = Point(0.5, 0.95)     # clicking here only brings up the player controls
VISIT_S = 900                # longest time in one branch
MAX_FAILS = 6                # visits to one card that open nothing before it is left alone
MAX_BLIND = 2                # the same for visits that did not even try another option
STEPS = {(0, -1): (0, 0.35), (0, 1): (0, -0.35), (1, 0): (-0.5, 0), (-1, 0): (0.5, 0)}    # view moves -> drag
TO_MAP = re.compile(r"go back|map|chapter select|return", re.I)


class BranchDone(Exception):
    """The branch was played, or cannot go on. Carries a button that leads back, if one is known."""

    def __init__(self, why: str, button: Point | None = None):
        super().__init__(why)
        self.button = button


class Stopped(Exception):
    pass


class LetTimerRun(Exception):
    """Every option was taken already. Letting a timed choice run out is one more branch."""

    def __init__(self, options):
        super().__init__("letting the timer run out")
        self.options = options


@dataclass(eq=False)
class Card:
    look: np.ndarray
    state: tuple[int, int]      # unseen branches, and the place of the first one
    tried: list[Point] = field(default_factory=list)
    fails: int = 0
    blind: int = 0
    waited: bool = False        # the choice was left to run out once


class Target(Picker):
    """Takes the unseen option at the first choice of a visit, and what Claude suggests after that."""

    def aim(self, card: Card, rank: int) -> None:
        self.card, self.rank, self.first = card, rank, None
        self.pending = None      # the option chosen but not clicked yet
        self._run.clear()

    def clicked(self) -> None:
        """Only a real click counts as a try. The machine cancels a click when the choice changes first."""
        if self.pending:
            self.card.tried.append(self.pending)
            self.pending = None

    def untried(self, points: list[Point]) -> list[Point]:
        return [p for p in points if all(abs(p.x - t.x) + abs(p.y - t.y) > 0.05 for t in self.card.tried)]

    def pick(self, options, suggested):
        if self.first is not None and not self.pending:
            if self._key(options) == self.first:
                raise BranchDone("back at the same choice")
            return super().pick(options, suggested)
        self.first = self._key(options)
        places = self.untried([o.at for o in options])
        fresh = [o for o in options if o.enabled and o.at in places]
        if not fresh:
            if not self.card.waited:
                self.card.waited = True
                self.card.tried.append(Point(-1, -1))     # counts as a try
                raise LetTimerRun(options)
            self.card.fails = MAX_FAILS
            raise BranchDone("every option was tried")
        wanted = options[self.rank] if -len(options) <= self.rank < len(options) else None
        chosen = wanted if wanted in fresh else fresh[0]
        self.pending = chosen.at
        return chosen


class Unlocker:
    def __init__(self, cfg, window, pool, record):
        self.cfg, self.window = cfg, window
        self.mouse, self.symbols = win.Input(), Templates(cfg.game_dir / "map")
        self.hands = GameHands(cfg, window, self.mouse, False)
        self.target = Target(cfg, random.Random())
        self.claude = Claude(cfg, Budget(cfg))
        self.machine = Machine(cfg, Detector(cfg), self, self.target, self.hands, pool)
        self._qte, self.hands.qte = self.hands.qte, self.qte
        self.cards: list[Card] = []
        self.acted = self.idle = False
        self.paused, self.stop = deque(), threading.Event()
        win.Hotkeys({"f9": lambda: self.paused.clear() if self.paused else self.paused.append(1), "f10": self.stop.set})
        self.capture = Capture(window)
        self.video = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), 4, (1280, 720)) if record else None
        self._filmed = 0.0

    # The two places where the state machine calls out.
    def decide(self, frame, subtitles, deadline):
        d = self.claude.decide(frame, subtitles, deadline)
        print(f"[claude] {d.screen_type} {[o.text for o in d.options]}")
        if d.screen_type == "menu":
            raise BranchDone("menu", next((o.at for o in d.options if TO_MAP.search(o.text)), None))
        return d

    def qte(self, action):
        self.acted = True
        if self.idle:
            print("[qte] letting it fail on purpose")
        else:
            self._qte(action)

    def look(self) -> np.ndarray:
        """The next frame. Waits while paused, minimized, or while the user moves the mouse."""
        quiet_at = 0.0
        while True:
            if self.stop.is_set():
                raise Stopped("F10")
            now = time.monotonic()
            if self.mouse.user_moved_mouse():
                if not quiet_at:
                    print(f"[pause] you moved the mouse, waiting {self.cfg.user_mouse_pause_s}s")
                quiet_at = now + self.cfg.user_mouse_pause_s
            frame = self.capture.grab()
            if frame is not None and self.video and now - self._filmed >= 0.25:
                self._filmed = now
                self.video.write(cv2.resize(frame, (1280, 720)))
            if frame is not None and now >= quiet_at and not self.paused:
                if quiet_at:
                    self.restart()
                return frame
            time.sleep(0.05)

    def restart(self) -> None:
        """Forget any half-handled choice and its late answer."""
        self.machine.state, self.machine.attempt, self.machine._last_call = State.WATCHING, None, None
        self.machine.resume()

    def wait(self, seconds: float) -> np.ndarray:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.look()
            time.sleep(0.05)
        return self.look()

    def tap(self, at: Point) -> None:
        self.look()
        if not self.hands.ready(at):
            raise Stopped("the game window could not be brought to the front")
        self.hands.click(at)

    def pan(self, dx: float, dy: float = 0.0) -> np.ndarray:
        self.look()
        start = Point(0.5 - dx / 2, 0.6 - dy / 2)
        if not self.hands.ready(start):
            raise Stopped("the game window could not be brought to the front")
        content = self.window.content()
        self.mouse.pan(to_screen(start, content), to_screen(Point(0.5 + dx / 2, 0.6 + dy / 2), content))
        return self.wait(0.5)

    def zoom_out(self) -> np.ndarray:
        self.look()
        self.hands.ready(Point(0.5, 0.5))
        self.mouse.move(*to_screen(Point(0.5, 0.5), self.window.content()))
        for _ in range(5):
            self.mouse.wheel(-1)
            time.sleep(0.05)
        return self.wait(1)

    def learn_map(self) -> None:
        """Needs the map open the first time. Later runs use the saved empty map and can start from any scene."""
        saved = self.cfg.game_dir / "state" / "empty_map.png"
        if saved.exists():
            self.map = ChapterMap([cv2.imread(str(saved))], self.symbols, self.cfg.map_trace)
            self.open_map(None)
            return
        self.zoom_out()
        for _ in range(4):
            self.pan(0.6)
        views, row = [], 0
        for target, step in ((-2, -0.5), (0, 0.5), (2, -0.5)):      # scenes crowd the middle row
            row = self.change_row(row, target)
            views += [self.look()] + [self.pan(step) for _ in range(9)]
        self.map = ChapterMap(views, self.symbols, self.cfg.map_trace)
        saved.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(saved), self.map.empty)

    def record_of(self, branch: Branch) -> Card:
        for card in self.cards:
            if same_card(card.look, branch.look):
                if branch.whole and card.state != (branch.unseen, branch.rank):
                    card.state, card.fails, card.blind = (branch.unseen, branch.rank), 0, 0
                return card
        self.cards.append(Card(branch.look, (branch.unseen, branch.rank)))
        return self.cards[-1]

    def change_row(self, row: int, target: int) -> int:
        for _ in range(abs(target - row)):
            self.pan(0, 0.35 if target > row else -0.35)
        return target

    def next_branch(self) -> tuple[Branch, Card] | None:
        def usable(frame):
            for b in sorted(self.map.branches(frame), key=lambda b: b.card.x):
                card = self.record_of(b)
                if card.fails < MAX_FAILS:
                    return b, card

        # Earlier cards first: start at the left end, where the chapter begins. The map is one connected drawing,
        # so only go where a line or card leaves the view. Empty space is never searched.
        frame = self.zoom_out()
        while (-1, 0) in self.map.leaves(frame):
            before, frame = frame, self.pan(*STEPS[(-1, 0)])
            if self.map.same_view(before, frame):
                break
        at = (0, 0)
        seen, path = {at}, []
        while True:
            if found := usable(frame):
                return found
            sides = self.map.leaves(frame)
            while True:
                step = next((d for d in STEPS if d in sides and (at[0] + d[0], at[1] + d[1]) not in seen), None)
                if step:
                    break
                if not path:
                    return None
                back, sides = path.pop()
                self.pan(*STEPS[(-back[0], -back[1])])
                at = (at[0] - back[0], at[1] - back[1])
            path.append((step, sides))
            before, frame = frame, self.pan(*STEPS[step])
            at = (at[0] + step[0], at[1] + step[1])
            seen.add(at)
            if self.map.same_view(before, frame):              # the map does not go further this way
                path.pop()
                at = (at[0] - step[0], at[1] - step[1])

    def visit(self, branch: Branch, card: Card) -> None:
        """Plays from the card until the new branch is over. The skip button exists only in scenes already seen."""
        self.target.aim(card, branch.rank)
        self.acted, self.idle, self.marked = False, card.fails % 2 == 0, None
        self.restart()
        self.tap(branch.card)
        self.wait(2)
        began = time.monotonic()
        tap_at, waiting_since = began, None
        while time.monotonic() - began < VISIT_S:
            frame = self.look()
            now = time.monotonic()
            if self.map.shown(frame):
                raise BranchDone("the map is open")
            if self.machine.paused_until == float("inf"):
                raise BranchDone("the agent got stuck")
            playing = self.symbols.find("playing", frame, 0.92)
            if not playing and self.symbols.find("back", frame) and self.look_closer(frame):
                tap_at, waiting_since = time.monotonic() + 4, None
                continue
            if self.acted or not playing:
                try:
                    self.machine.step(now, frame)
                except LetTimerRun as e:
                    self.let_timer_run(e.options)
                    tap_at, waiting_since = time.monotonic() + 4, None
                    continue
            if self.machine.state is State.VERIFYING:
                self.acted = True
                self.target.clicked()
            if self.machine.state not in (State.WATCHING, State.COOLDOWN):
                waiting_since, tap_at = None, now + 4
                time.sleep(0.03)
                continue
            skip = self.symbols.find("skip", frame)
            back = self.symbols.find("back", frame)
            if skip and self.acted:
                raise BranchDone("the new scene is over")
            if skip:
                print("[skip] already seen")
                self.tap(skip[0])
                self.restart()
                tap_at, waiting_since = time.monotonic() + 2, None
            elif back and not playing:
                waiting_since = waiting_since or now
                if now - waiting_since > 0.6 and self.machine.state is State.WATCHING:
                    self.machine.attempt = Attempt(triggered_at=now)
                    self.machine.state = State.CANDIDATE
            else:
                waiting_since = None
                if now >= tap_at and not back:
                    self.tap(QUIET)
                    tap_at = time.monotonic() + (6 if self.acted else 2)
            time.sleep(0.05)
        raise BranchDone("time is up")

    def let_timer_run(self, options) -> None:
        """Clicks nothing until the options are gone, then watches the scene that follows like any new one."""
        print("[timer] every option was tried, letting the choice run out")
        scene = Scene.of(self.look(), [o.at for o in options])
        end = time.monotonic() + 60
        while time.monotonic() < end and not scene.gone(self.look(), self.cfg.changed_threshold):
            time.sleep(0.25)
        self.acted = True
        self.restart()

    def look_closer(self, frame: np.ndarray) -> bool:
        """On a screen of marked things to look at, clicks one that is new. Claude is not needed for these."""
        marks = self.symbols.markers(frame)
        if len(marks) < 2:
            return False
        if not self.acted:
            fresh = self.target.untried(marks)
            if not fresh:
                self.wait(1)                      # a marker that blinks may be missing from one frame
                fresh = self.target.untried(self.symbols.markers(self.look()))
            if not fresh:
                self.target.card.fails = MAX_FAILS
                raise BranchDone("every marker was tried")
            self.target.card.tried.append(fresh[0])
            self.target.first = "markers"
            self.marked, self.acted = fresh[0], True
            print(f"[marker] one of {len(marks)}, at {fresh[0].x:.2f}, {fresh[0].y:.2f}")
        elif self.marked is None:
            raise BranchDone("back at a screen of markers")
        self.tap(self.marked)
        self.restart()
        self.wait(3)
        return True

    def open_map(self, button: Point | None) -> None:
        for attempt in range(12):
            frame = self.look()
            if self.map.shown(frame):
                return
            if back := self.symbols.find("back", frame):
                self.tap(back[0])
                self.wait(3)
            elif attempt in (1, 6) and not button:          # a results page shows its buttons late
                try:
                    self.decide(self.wait(3), [], time.monotonic() + 20)
                except BranchDone as e:
                    button = e.button
                except CallFailed:
                    pass
            elif button:
                self.tap(button)
                button = None
                self.wait(4)
            else:
                self.tap(QUIET)
                self.wait(0.5 if attempt % 3 else 4)
        raise Stopped("could not get back to the map")

    def run(self) -> None:
        self.learn_map()
        while found := self.next_branch():
            branch, card = found
            number = self.cards.index(card) + 1
            print(f"[map] card {number}: {branch.unseen} unseen, trying branch {branch.rank + (branch.rank >= 0)}, failed visits {card.fails}")
            card.fails += 1
            tried = len(card.tried)
            try:
                self.visit(branch, card)
            except BranchDone as e:
                print(f"[done] {e}")
                card.blind += len(card.tried) == tried
                if card.blind >= MAX_BLIND:
                    card.fails = MAX_FAILS
                self.open_map(e.button)
        stuck = [i + 1 for i, c in enumerate(self.cards) if c.fails >= MAX_FAILS]
        print(f"[map] nothing left to open. Cards given up on: {stuck or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", help="folder name under games/ (optional when there is only one)")
    ap.add_argument("--record", help="save a video of the run to this .mp4 file")
    args = ap.parse_args()
    win.set_dpi_aware()
    cfg = replace(load(args.game), decision_deadline_s=20)   # a late pick is better than none here
    with ThreadPoolExecutor(1) as pool:
        unlocker = Unlocker(cfg, win.Window(cfg.window_title), pool, args.record)
        print("Open the chapter map first. F9 pauses, F10 stops.")
        try:
            unlocker.run()
        except (KeyboardInterrupt, win.WindowGone, LimitReached, Stopped) as e:
            print(f"Stopped: {e or type(e).__name__}")
        finally:
            unlocker.capture.close()
            if unlocker.video:
                unlocker.video.release()


if __name__ == "__main__":
    main()
