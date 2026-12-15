"""Plays an FMV game: watches the window, asks Claude which option to take, and clicks it."""
import argparse
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

from fmv import win
from fmv.brain import Budget, Claude, LimitReached, OcrStub, Picker
from fmv.capture import Capture
from fmv.config import load
from fmv.detector import Detector
from fmv.geometry import Point, to_screen
from fmv.machine import Machine, State


class GameHands:
    def __init__(self, cfg, window, mouse, dry_run):
        self.cfg, self.window, self.mouse, self.dry_run = cfg, window, mouse, dry_run

    def ready(self, at):
        return self.window.to_front() and self.window.owns(*to_screen(at, self.window.content()))

    def click(self, at):
        content = self.window.content()
        self.mouse.click(*to_screen(at, content))
        self.mouse.move(*to_screen(Point(*self.cfg.neutral_point), content))

    def keys(self, index):
        for _ in range(index):
            self.mouse.press(self.cfg.keyboard_next)
        self.mouse.press(self.cfg.keyboard_confirm)

    def qte(self, action):
        if not self.ready(action.at):
            print("[cancel] the game window could not be brought to the front")
            return
        content = self.window.content()
        at, to = to_screen(action.at, content), to_screen(action.to, content)
        if action.kind == "swipe":
            self.mouse.drag(at, to, 0.25)
        elif action.kind == "hold":
            self.mouse.drag(at, at, self.cfg.qte_seconds)
        elif action.kind == "key":
            self.mouse.press(action.key)
        elif action.kind == "click":
            self.mouse.click(*at)
        else:
            end = time.monotonic() + self.cfg.qte_seconds
            while time.monotonic() < end:
                self.mouse.click(*at)
        self.mouse.move(*to_screen(Point(*self.cfg.neutral_point), content))

    def show(self, frame, at, label):
        out = frame.copy()
        h, w = out.shape[:2]
        cv2.drawMarker(out, (int(at.x * w), int(at.y * h)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.circle(out, (int(at.x * w), int(at.y * h)), 24, (0, 0, 255), 3)
        self._save("logs/dry_run", "click", out)
        cv2.imshow("FMV agent dry run", out)
        cv2.waitKey(1)

    def alert(self, message):
        win.beep()
        print(f"\n*** ATTENTION: {message}\n")

    def save_rejected(self, frame, kind):
        self._save("examples/normal_candidates", kind, frame)

    def _save(self, folder, name, image):
        path = self.cfg.game_dir / folder
        path.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}.jpg"), image)


class Subtitles:
    """Reads the bottom of the picture about once a second, without blocking the main loop."""

    def __init__(self, into: list, pool):
        self._ocr, self._into, self._pool = Ocr(), into, pool
        self._job, self._next = None, 0.0

    def feed(self, now, frame):
        if now >= self._next and (self._job is None or self._job.done()):
            self._next = now + 1
            self._job = self._pool.submit(self._read, frame[int(frame.shape[0] * 0.7):])

    def _read(self, strip):
        for text, _ in self._ocr.blocks(strip):
            if text not in self._into[-3:]:
                self._into.append(text)
        del self._into[:-20]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", help="folder name under games/ (optional when there is only one)")
    ap.add_argument("--dry-run", action="store_true", help="show the click point instead of clicking")
    ap.add_argument("--no-api", action="store_true", help="use local OCR instead of Claude")
    args = ap.parse_args()

    win.set_dpi_aware()
    cfg = load(args.game)
    window = win.Window(cfg.window_title)
    decider = OcrStub() if args.no_api else Claude(cfg, Budget(cfg))
    detector = Detector(cfg)
    mouse = win.Input()
    with ThreadPoolExecutor(1) as calls, ThreadPoolExecutor(1) as reading:
        machine = Machine(cfg, detector, decider, Picker(cfg, random.Random()),
                          GameHands(cfg, window, mouse, args.dry_run), calls)
        subtitles = Subtitles(machine.subtitles, reading) if cfg.send_subtitles and not args.no_api else None
        toggles, stop = deque(), threading.Event()
        win.Hotkeys({"f9": lambda: toggles.append(1), "f10": stop.set})
        capture = Capture(window)
        print(f"Watching {cfg.window_title!r}. F9 pauses, F10 stops." + (" DRY RUN." if args.dry_run else ""))
        try:
            run(cfg, machine, capture, mouse, toggles, stop, subtitles)
        except (KeyboardInterrupt, win.WindowGone, LimitReached) as e:
            print(f"Stopped: {e or type(e).__name__}")
        finally:
            capture.close()


def run(cfg, machine, capture, mouse, toggles, stop, subtitles):
    while not stop.is_set():
        started = time.monotonic()
        while toggles:
            toggles.popleft()
            if started < machine.paused_until:
                machine.resume()
            else:
                machine.pause(float("inf"), "F9")
        if mouse.user_moved_mouse() and machine.paused_until != float("inf"):
            until = started + cfg.user_mouse_pause_s
            if started >= machine.paused_until:
                machine.pause(until, f"you moved the mouse, waiting {cfg.user_mouse_pause_s}s")
            machine.paused_until = until
        frame = capture.grab()
        if frame is not None:
            if subtitles:
                subtitles.feed(started, frame)
            machine.step(started, frame)
        cv2.waitKey(1)
        interval = 1 / cfg.sample_fps if machine.state is State.WATCHING else 0.05
        stop.wait(max(interval - (time.monotonic() - started), 0))
    print("Stopped: F10")


if __name__ == "__main__":
    main()
