"""The state machine. It owns all timing and talks to the outside only through `hands`."""
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Protocol

import numpy as np

from .brain import Action, CallFailed, Decision, NetworkDown, Option
from .config import Config
from .detector import Scene
from .geometry import Point, clickable
from .ring import Ring, RingFinder

CLICK_LEAD_S = 0.06      # the mouse settles this long before the button goes down


class State(Enum):
    WATCHING = auto()
    CANDIDATE = auto()
    CONFIRMING = auto()
    ACTING = auto()
    VERIFYING = auto()
    COOLDOWN = auto()
    AIMING = auto()          # a timing ring is closing, the click is already planned


class Hands(Protocol):
    dry_run: bool

    def ready(self, at: Point) -> bool: ...       # window in front, and it owns this point
    def click(self, at: Point) -> None: ...       # then parks the mouse
    def keys(self, index: int) -> None: ...
    def qte(self, action: Action) -> None: ...
    def show(self, frame, at: Point, label: str) -> None: ...
    def alert(self, message: str) -> None: ...
    def save_rejected(self, frame, kind: str) -> None: ...


@dataclass
class Attempt:
    """Everything about the choice being handled. Dropped as a whole, so nothing stale survives."""
    triggered_at: float
    seen: tuple[Point, ...] = ()
    frame: np.ndarray | None = None
    call: Future | None = None
    recheck_at: float | None = None
    single: Decision | None = None
    options: tuple[Option, ...] = ()
    target: Option | None = None
    path: str = "claude"
    scene: Scene | None = None
    acted_at: float = 0.0
    used_keys: bool = False


@dataclass
class Layout:
    embedding: np.ndarray
    points: tuple[Point, ...]


@dataclass
class Machine:
    cfg: Config
    detector: object
    decider: object
    picker: object
    hands: Hands
    pool: Executor
    state: State = State.WATCHING
    paused_until: float = 0.0
    attempt: Attempt | None = None
    handled: Scene | None = None
    rejected: Scene | None = None
    rejections: int = 0
    layout: Layout | None = None
    input_failures: int = 0
    network_failures: int = 0
    wait_until: float = 0.0
    subtitles: list[str] = field(default_factory=list)
    _last_call: Future | None = None
    _rings: RingFinder = field(default_factory=RingFinder)
    _ring: Ring | None = None

    def pause(self, until: float, why: str) -> None:
        print(f"[pause] {why}")
        self.paused_until = until
        self.state, self.attempt = State.WATCHING, None
        self.detector.reset()

    def resume(self) -> None:
        print("[resume] watching")
        self.paused_until = 0.0
        self.rejected, self.rejections, self.handled = None, 0, None
        self.detector.reset()

    def step(self, now: float, frame: np.ndarray) -> None:
        if now >= self.paused_until:
            getattr(self, f"_{self.state.name.lower()}")(now, frame)

    def _gone(self, scene: Scene, frame) -> bool:
        return scene.gone(frame, self.cfg.changed_threshold)

    def _go(self, state: State) -> None:
        self.state = state

    def _cool(self, now: float, seconds: float | None = None) -> None:
        self.attempt = None
        self.wait_until = now + (self.cfg.cooldown_s if seconds is None else seconds)
        self._go(State.COOLDOWN)

    def _ring_closes(self, now, frame) -> bool:
        if not self.cfg.qte_actions:
            return False
        ring = self._rings.find(now, frame)
        if ring is None or not clickable(ring.at, self.cfg.no_click_zones):
            return False
        print(f"[ring] closing, click in {ring.hit_at - now:.2f}s")
        self._ring = ring
        self._go(State.AIMING)
        return True

    def _aiming(self, now, frame) -> None:
        ring = self._ring
        if now < ring.hit_at - CLICK_LEAD_S:
            return
        if self.hands.dry_run:
            self.hands.show(frame, ring.at, "ring")
        else:
            self.hands.qte(Action("click", ring.at, ring.at))
        print(f"[ring] clicked {now - ring.hit_at:+.2f}s from the planned moment")
        self.detector.ignore(frame)    # its instruction stays up for a moment
        self._rings.reset()
        self._cool(now, 0.5)

    def _watching(self, now, frame) -> None:
        if self._ring_closes(now, frame):
            return
        likely = self.detector.observe(frame)
        if self.handled:
            if not self._gone(self.handled, frame):
                return
            self.handled = None
        if likely and (self._last_call is None or self._last_call.done()):
            print(f"[detect] likely choice, score {self.detector.score:.2f}")
            self.attempt = Attempt(triggered_at=now, seen=self.detector.points)
            self._go(State.CANDIDATE)

    def _candidate(self, now, frame) -> None:
        if now - self.attempt.triggered_at >= self.cfg.debounce_s:
            self._ask(frame)
            self._go(State.CONFIRMING)

    def _ask(self, frame) -> None:
        a = self.attempt
        a.frame = frame
        a.call = self._last_call = self.pool.submit(
            self.decider.decide, frame, list(self.subtitles), a.triggered_at + self.cfg.decision_deadline_s)

    def _confirming(self, now, frame) -> None:
        a = self.attempt
        late = now - a.triggered_at > self.cfg.decision_deadline_s
        if a.recheck_at is not None:
            if now >= a.recheck_at:
                a.recheck_at = None
                self._ask(frame)
        elif a.call.done():
            try:
                decision = a.call.result()
            except NetworkDown:
                self.network_failures += 1
                wait = min(self.cfg.cooldown_s * 2 ** self.network_failures, 60)
                print(f"[network] no connection, next try in {wait:.0f}s")
                self._cool(now, wait)
                return
            except CallFailed as e:
                if a.single:
                    self._act_on(now, a.single)
                else:
                    self._fallback(now, frame, f"no usable answer ({e})")
                return
            self.network_failures = 0
            if late and not a.single:
                self._fallback(now, frame, "answer came too late")
            else:
                self._judge(now, frame, decision)
        elif late:
            if a.single:
                self._act_on(now, a.single)
            else:
                self._fallback(now, frame, "no answer in time")

    def _judge(self, now, frame, d: Decision) -> None:
        a = self.attempt
        acts = d.screen_type == "choice" or (d.screen_type == "menu" and self.cfg.act_on_menu
                                             and d.pick is not None and d.options[d.pick].enabled)
        allowed = [o for o in d.options if clickable(o.at, self.cfg.no_click_zones)]
        if acts and any(o.enabled for o in allowed):
            if d.screen_type == "choice" and len(allowed) == 1 and not a.single:
                a.single, a.recheck_at = d, now + self.cfg.single_option_recheck_s
                return
            self._act_on(now, d)
        elif a.single:
            self._act_on(now, a.single)
        elif d.screen_type == "qte":
            self._quick(now, d.action, frame)
        else:
            self._reject(now, d.screen_type)

    def _quick(self, now, action: Action | None, frame) -> None:
        a = self.attempt
        waited = f"{now - a.triggered_at:.2f}s after detection"
        if action is None or not self.cfg.qte_actions or not clickable(action.at, self.cfg.no_click_zones):
            print(f"[qte] no action taken: {action}")
        elif a.seen and Scene.of(a.frame, a.seen).gone(frame, self.cfg.changed_threshold):
            print(f"[cancel] the quick-time event was over, {waited}")
        elif self.hands.dry_run:
            print(f"[dry-run] would {action.kind} {action.key}, {waited}")
            self.hands.show(a.frame, action.to, f"{action.kind} {action.key}")
            self.handled = Scene.of(a.frame, a.seen)
        else:
            print(f"[qte] {action.kind} {action.key}, {waited}")
            self.hands.qte(action)
        self._cool(now)

    def _reject(self, now, kind: str) -> None:
        a = self.attempt
        self.hands.save_rejected(a.frame, kind)
        if kind == "menu":
            print("[menu] not clicking, waiting for it to close")
            self.handled = Scene.of(a.frame)
            self._cool(now)
            return
        self.detector.ignore(a.frame)
        same = self.rejected and not self.rejected.gone(a.frame, self.cfg.still_threshold)
        self.rejections = self.rejections + 1 if same else 1
        self.rejected = Scene.of(a.frame)
        self._cool(now)
        if self.rejections >= 3:
            self.hands.alert("The screen is still but no usable options were found 3 times. "
                             "Options may only appear on hover, or all of them are locked. Press F9 to resume.")
            self.pause(float("inf"), "needs you")

    def _act_on(self, now, d: Decision) -> None:
        a = self.attempt
        a.options = tuple(o for o in d.options if clickable(o.at, self.cfg.no_click_zones))
        suggested = d.options[d.pick] if d.pick is not None else None
        a.target = suggested if d.screen_type == "menu" and suggested in a.options \
            else self.picker.pick(a.options, suggested)
        a.scene = Scene.of(a.frame, tuple(o.at for o in a.options))
        self.rejections = 0
        self._go(State.ACTING)

    def _fallback(self, now, frame, why: str) -> None:
        a = self.attempt
        points = self._similar_layout(a.frame)
        if not points:
            print(f"[fallback] {why}. No similar earlier choice, skipping")
            self._cool(now)
            return
        print(f"[fallback] {why}. Using the first option's place from the last similar choice")
        a.options = tuple(Option(f"remembered {i}", p) for i, p in enumerate(points))
        a.target, a.path = a.options[0], "fallback"
        a.scene = Scene.of(a.frame, points)
        self._go(State.ACTING)

    def _similar_layout(self, frame) -> tuple[Point, ...]:
        if self.layout and float(self.layout.embedding @ self.detector.embed(frame)) >= self.cfg.layout_similarity:
            return self.layout.points
        return ()

    def _acting(self, now, frame) -> None:
        a = self.attempt
        if self._gone(a.scene, frame):
            print("[cancel] the choice was gone before the click")
            self._cool(now)
            return
        label = f"{a.target.text} ({a.path}, {now - a.triggered_at:.2f}s after detection)"
        if self.hands.dry_run:
            print(f"[dry-run] would click: {label}")
            self.hands.show(frame, a.target.at, label)
            self._finish(now)
            self.handled = a.scene
            return
        if not self.hands.ready(a.target.at):
            print("[cancel] the game window could not be brought to the front")
            self._cool(now)
            return
        self.hands.click(a.target.at)
        print(f"[click] {label}")
        a.acted_at = now
        self._go(State.VERIFYING)

    def _verifying(self, now, frame) -> None:
        a = self.attempt
        if self._gone(a.scene, frame):
            self.input_failures = 0
            if a.path == "claude":
                self.picker.picked(a.options, a.target)
            self._finish(now)
        elif now - a.acted_at < self.cfg.verify_s:
            return
        elif not a.used_keys and self.hands.ready(a.target.at):
            print("[verify] click had no effect, trying the keyboard")
            self.hands.keys(a.options.index(a.target))
            a.used_keys, a.acted_at = True, now
        else:
            self.input_failures += 1
            self.hands.alert("The game did not react to the click or the keyboard. " + (
                "This keeps happening, so the game is probably blocking synthetic input. If it runs as "
                "administrator, run the agent as administrator too." if self.input_failures > 1
                else "Press F9 to resume."))
            self.pause(float("inf"), "input had no effect")

    def _finish(self, now) -> None:
        a = self.attempt
        if a.path == "claude":
            self.layout = Layout(self.detector.embed(a.frame), tuple(o.at for o in a.options if o.enabled))
        self.detector.reset()
        self._cool(now)

    def _cooldown(self, now, frame) -> None:
        if not self._ring_closes(now, frame) and now >= self.wait_until:
            self._go(State.WATCHING)
