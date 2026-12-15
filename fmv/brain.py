"""Turns one frame into a Decision: the Claude call, its cost limits, and a free OCR stand-in."""
import base64
import json
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import anthropic
import cv2
import numpy as np

from .config import Config
from .geometry import Point
from .keys import KEYS
from .ocr import Ocr

SEND_WIDTH = 784
SCREEN_TYPES = ("choice", "qte", "menu", "dialogue", "other")
ACTIONS = ("swipe", "click", "mash", "hold", "key")

SYSTEM = """You read single frames from interactive movies (FMV games) and report what the player can do. A program \
clicks the point you return, so a wrong screen_type or a wrong point does real harm. Report only what is visible.

Choose screen_type:
- "choice": the game waits for the player to pick between answers, actions or objects. Options are short pieces of \
text or labelled pictures that the player can click. They usually sit on their own plate, box, band, bubble or icon, \
and each is separate from the others. There are usually 2 to 4. They can be side by side, stacked in a list, or \
placed anywhere around the picture, for example next to people or objects. A timer bar or ring may be visible. \
Another form is a scene to look around in: the same small marker icon, such as an eye, a magnifier, footprints, a hand or a dot, \
sits on several things in the picture, often without any text. Then each marker is an option. This also holds when \
the scene is a screen inside the story, such as a wall of security camera feeds: feeds with markers are a "choice", \
never a "menu". Feeds without markers are not options. Options can also be \
only names: two or more separate name labels on plates at the same time, one by each person, are a "choice".
- "qte": a quick-time event. The player must press a key, click fast, or follow a moving target right now. \
Signs are a big arrow, a key symbol, a shrinking timer bar, and a short order such as "Dodge!".
- "menu": pause, settings, save or load, main menu, chapter select, gallery, shop, game-over screens and the results \
page after a chapter, which often shows character cards with progress bars.
- "dialogue": a scene with subtitles or a speaker name and nothing to pick.
- "other": anything else, for example video without text, loading screens, credits or logos.

Subtitles are the most common mistake. A subtitle is one sentence, or two lines of one sentence, centred near the \
bottom, that says what a person in the scene is speaking. It is not an option, even when it has a dark band behind \
it. Two lines of one sentence are one text, not two options. If you see only a subtitle, answer "dialogue". Text \
that belongs to the filmed scene is not an option either: phone screens, call buttons on a filmed phone, signs, \
letters, clothing and computer windows. If you are not sure that the player can pick something, do not answer \
"choice".

Fill in options:
- For "choice", list every option in reading order, top to bottom and then left to right. For "menu", list the \
buttons. Otherwise return an empty list.
- text: the exact words on the option, in the original language, with line breaks replaced by one space. For a \
picture without text, describe it in a few words. For a marker, name the thing that it sits on.
- x, y: the centre of the option as absolute pixels in the image you received. The origin is the top left corner. \
Point at the middle of the words, not at the edge of the plate. If there is a marker, point at the marker itself.
- enabled: false when the game shows that the option cannot be picked yet, for example it is greyed out or clearly \
dimmer than the other options, crossed out, has a lock icon, or names a requirement that is not met. Still list it. \
Otherwise true. A see-through plate is a normal style and does not mean that the option is locked.
- Leave out interface controls: back arrows, rewind, play, pause, fast-forward, skip to next scene, mute or voice, \
settings, auto-play, volume and history buttons. They can appear over any scene, also in the place where options \
usually are. A scene that shows only these controls, with or without a subtitle, is "dialogue" or "other", even when \
the video is paused.

Fill in pick:
- For "choice", pick is the 0-based index in options that best fits the player's goal. If no goal is given, pick \
the option that moves the story forward. Never pick an option with enabled false. Use null if all are locked.
- For "menu", pick is the button that continues, resumes or retries. Use null if there is none.
- Otherwise pick is null.

Fill in action, only for "qte". Otherwise use null:
- kind: "swipe" for an arrow or a drag, "click" for one click, "mash" for many fast clicks, "hold" for a long press, \
"key" for a keyboard key.
- x, y: where to click, hold or start the swipe, in pixels. to_x, to_y: where the swipe ends. Swipe in the direction \
that the arrow points, along the arrow, over at least a third of the picture height. For other kinds repeat x and y.
- key: the key to press in lower case, for example "e", "space" or "left". Use "" for mouse actions.

reason: at most 15 words on why you picked it, or on why this is not a choice."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["screen_type", "options", "pick", "action", "reason"],
    "properties": {
        "screen_type": {"type": "string", "enum": list(SCREEN_TYPES)},
        "options": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["text", "x", "y", "enabled"],
            "properties": {"text": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"},
                           "enabled": {"type": "boolean"}}}},
        "pick": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "action": {"anyOf": [{"type": "null"}, {
            "type": "object", "additionalProperties": False, "required": ["kind", "x", "y", "to_x", "to_y", "key"],
            "properties": {"kind": {"type": "string", "enum": list(ACTIONS)}, "x": {"type": "integer"},
                           "y": {"type": "integer"}, "to_x": {"type": "integer"}, "to_y": {"type": "integer"},
                           "key": {"type": "string"}}}]},
        "reason": {"type": "string"},
    },
}


class BadReply(Exception):
    """The model answered, but the answer cannot be used."""


class CallFailed(Exception):
    """No usable answer this time. Keep watching."""


class NetworkDown(Exception):
    pass


class LimitReached(Exception):
    """A cost limit or an account problem. The agent must stop."""


@dataclass(frozen=True)
class Option:
    text: str
    at: Point
    enabled: bool = True


@dataclass(frozen=True)
class Action:
    """What a quick-time event asks for."""
    kind: str
    at: Point
    to: Point
    key: str = ""


@dataclass(frozen=True)
class Decision:
    screen_type: str
    options: tuple[Option, ...]
    pick: int | None
    reason: str
    action: Action | None = None


def send_size(width: int, height: int) -> tuple[int, int]:
    return SEND_WIDTH, max(round(height * SEND_WIDTH / width / 28), 1) * 28


def _parse_action(a: dict, width: int, height: int) -> Action:
    if a["kind"] not in ACTIONS or (a["kind"] == "key" and a["key"] not in KEYS):
        raise BadReply(f"unknown action: {a}")
    for x, y in ((a["x"], a["y"]), (a["to_x"], a["to_y"])):
        if not (0 <= x < width and 0 <= y < height):
            raise BadReply(f"action outside the image: {a}")
    return Action(a["kind"], Point(a["x"] / width, a["y"] / height), Point(a["to_x"] / width, a["to_y"] / height),
                  a["key"])


def parse_reply(text: str, width: int, height: int) -> Decision:
    try:
        raw = json.loads(text)
        kind, pick = raw["screen_type"], raw["pick"]
        options = []
        for o in raw["options"]:
            if not (0 <= o["x"] < width and 0 <= o["y"] < height):
                raise BadReply(f"option outside the image: {o}")
            if type(o["enabled"]) is not bool:
                raise BadReply(f"enabled is not true or false: {o}")
            options.append(Option(str(o["text"]), Point(o["x"] / width, o["y"] / height), o["enabled"]))
        if kind not in SCREEN_TYPES:
            raise BadReply(f"unknown screen_type {kind!r}")
        if pick is not None and (type(pick) is not int or not 0 <= pick < len(options)):
            raise BadReply(f"pick {pick!r} out of range for {len(options)} options")
        if kind == "choice" and any(o.enabled for o in options) and pick is None:
            raise BadReply("choice without a pick")
        action = _parse_action(raw["action"], width, height) if kind == "qte" and raw["action"] else None
        return Decision(kind, tuple(options), pick, str(raw["reason"]), action)
    except (ValueError, KeyError, TypeError) as e:
        raise BadReply(f"malformed reply: {e!r}") from e


def cost_usd(usage, price) -> float:
    per_in, per_out = price
    return (usage.input_tokens * per_in
            + (usage.cache_creation_input_tokens or 0) * per_in * 1.25
            + (usage.cache_read_input_tokens or 0) * per_in * 0.1
            + usage.output_tokens * per_out) / 1e6


class Budget:
    """Counts calls before they are made and money after, and writes logs/calls.jsonl."""

    def __init__(self, cfg: Config, clock: Callable[[], float] = time.time):
        self._cfg, self._clock = cfg, clock
        self._calls = deque()
        self.usd = 0.0
        self._log = cfg.game_dir / "logs" / "calls.jsonl"
        self._log.parent.mkdir(parents=True, exist_ok=True)

    def take(self) -> None:
        now = self._clock()
        while self._calls and self._calls[0] <= now - 3600:
            self._calls.popleft()
        if len(self._calls) >= self._cfg.max_calls_per_hour:
            raise LimitReached(f"max_calls_per_hour reached ({self._cfg.max_calls_per_hour})")
        if self.usd >= self._cfg.max_usd_per_session:
            raise LimitReached(f"max_usd_per_session reached (${self.usd:.4f})")
        self._calls.append(now)

    def record(self, model: str, latency: float, usage=None, decision: Decision | None = None,
               error: str | None = None) -> None:
        usd = cost_usd(usage, self._cfg.prices[model]) if usage else None
        self.usd += usd or 0
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "latency_s": round(latency, 3),
               "tokens": usage and {"input": usage.input_tokens, "output": usage.output_tokens,
                                    "cache_read": usage.cache_read_input_tokens or 0,
                                    "cache_write": usage.cache_creation_input_tokens or 0},
               "usd": usd, "screen_type": decision and decision.screen_type,
               "pick": decision and decision.pick, "error": error}
        with self._log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        result = error or f"{decision.screen_type}, {len(decision.options)} options: {decision.reason}"
        print(f"[claude] {latency:.2f}s {result} | session ${self.usd:.5f}, {len(self._calls)} calls this hour")


class Claude:
    def __init__(self, cfg: Config, budget: Budget, client: anthropic.Anthropic | None = None):
        self._cfg, self._budget = cfg, budget
        self._client = client or anthropic.Anthropic(max_retries=0, timeout=cfg.api_timeout_s)

    def decide(self, frame: np.ndarray, subtitles: list[str], deadline: float) -> Decision:
        """deadline is time.monotonic(). After it a retry could not be used, so none is made."""
        size = send_size(frame.shape[1], frame.shape[0])
        jpeg = cv2.imencode(".jpg", cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        ask = f"The image is {size[0]}x{size[1]} pixels."
        if self._cfg.goal:
            ask += f"\nThe player's goal: {self._cfg.goal}"
        if subtitles:
            ask += "\nRecent subtitles, oldest first:\n" + "\n".join(subtitles)
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.b64encode(jpeg).decode()}},
                   {"type": "text", "text": ask}]
        error = None
        for model in (self._cfg.model, self._cfg.fallback_model):
            if error and time.monotonic() >= deadline:
                break
            try:
                return self._call(model, content, size)
            except (BadReply, anthropic.APITimeoutError, anthropic.RateLimitError,
                    anthropic.InternalServerError) as e:
                error = e
        raise CallFailed(str(error))

    def _call(self, model: str, content: list, size: tuple[int, int]) -> Decision:
        self._budget.take()
        start = time.monotonic()
        usage = None
        try:
            reply = self._client.messages.create(
                model=model, max_tokens=600, thinking={"type": "disabled"},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": content}])
            usage = reply.usage
            if reply.stop_reason != "end_turn":
                raise BadReply(f"stopped early: {reply.stop_reason}")
            decision = parse_reply(next(b.text for b in reply.content if b.type == "text"), *size)
        except Exception as e:
            self._budget.record(model, time.monotonic() - start, usage, error=f"{type(e).__name__}: {e}")
            if isinstance(e, anthropic.APIConnectionError) and not isinstance(e, anthropic.APITimeoutError):
                raise NetworkDown(str(e)) from e
            if isinstance(e, anthropic.APIStatusError) and e.status_code < 500 and e.status_code != 429:
                raise LimitReached(f"The API refused the request: {e}") from e
            raise
        self._budget.record(model, time.monotonic() - start, usage, decision)
        return decision


class OcrStub:
    """--no-api: every text block counts as an option. Free, and only good for testing the pipeline."""

    def __init__(self):
        self._ocr = Ocr()

    def decide(self, frame, subtitles, deadline) -> Decision:
        options = tuple(Option(t, p) for t, p in self._ocr.blocks(frame))
        print(f"[no-api] text found: {[o.text for o in options]}")
        if len(options) < 2:
            return Decision("dialogue", (), None, "fewer than two text blocks")
        return Decision("choice", options, 0, "OCR stub")


class Picker:
    """Applies the policy. Remembers earlier picks in state/choices.json for explore."""

    def __init__(self, cfg: Config, rng):
        self._cfg, self._rng = cfg, rng
        self._run = defaultdict(Counter)        # picks in this run, so that a retry does not repeat them
        self._file: Path = cfg.game_dir / "state" / "choices.json"
        self._seen = json.loads(self._file.read_text("utf-8")) if self._file.exists() else {}

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[\W_]+", " ", text.casefold()).strip()

    def _key(self, options) -> str:
        return " | ".join(sorted(self._norm(o.text) for o in options))

    def pick(self, options, suggested: Option | None) -> Option:
        """At least one option must be enabled. Locked ones only help to recognise the choice."""
        unlocked = [o for o in options if o.enabled]
        if self._cfg.policy == "random":
            return self._rng.choice(unlocked)
        if self._cfg.policy == "explore":
            counts = self._seen.get(self._key(options), {})
            return min(unlocked, key=lambda o: counts.get(self._norm(o.text), 0))
        if self._cfg.goal:
            before = self._run[self._key(options)]
            return min(unlocked, key=lambda o: (before[self._norm(o.text)], o != suggested))
        return unlocked[0]

    def picked(self, options, chosen: Option) -> None:
        self._run[self._key(options)][self._norm(chosen.text)] += 1
        counts = self._seen.setdefault(self._key(options), {})
        counts[self._norm(chosen.text)] = counts.get(self._norm(chosen.text), 0) + 1
        self._file.parent.mkdir(parents=True, exist_ok=True)
        part = self._file.with_suffix(".part")
        part.write_text(json.dumps(self._seen, ensure_ascii=False, indent=1), "utf-8")
        part.replace(self._file)
