import json
import random
import time
from types import SimpleNamespace as NS

import anthropic
import httpx2
import numpy as np
import pytest

from fmv.brain import (BadReply, Budget, CallFailed, Claude, LimitReached, NetworkDown, Option, Picker,
                       parse_reply, send_size)
from fmv.geometry import Point

FRAME = np.zeros((785, 1396, 3), np.uint8)
REQ = httpx2.Request("POST", "https://api.test")


SWIPE = {"kind": "swipe", "x": 392, "y": 112, "to_x": 392, "to_y": 336, "key": ""}


def reply_json(**over):
    return json.dumps({"screen_type": "choice", "pick": 1, "reason": "r",
                       "action": None, "options": [{"text": "A", "x": 196, "y": 224, "enabled": True},
                                   {"text": "B", "x": 588, "y": 224, "enabled": True}]} | over)


def message(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)],
              usage=NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=1000,
                       cache_creation_input_tokens=1000))


def status_error(cls, code):
    return cls("x", response=httpx2.Response(code, request=REQ), body=None)


class Client:
    def __init__(self, *results):
        self.results, self.models = list(results), []
        self.messages = NS(create=self.create)

    def create(self, **kw):
        self.models.append(kw["model"])
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def ask(cfg, *results, left=3.0):
    client = Client(*results)
    claude = Claude(cfg, Budget(cfg), client)
    return client, claude, lambda: claude.decide(FRAME, [], time.monotonic() + left)


def test_send_size_is_a_multiple_of_28():
    assert send_size(1396, 785) == (784, 448)
    assert send_size(1920, 800)[1] % 28 == 0


def test_parse_scales_points_to_fractions():
    d = parse_reply(reply_json(), 784, 448)
    assert d.options[0].at == Point(0.25, 0.5) and d.pick == 1


@pytest.mark.parametrize("text", [
    "not json", "[]", "{}", reply_json(pick=2), reply_json(pick=-1), reply_json(pick=None), reply_json(pick="1"),
    reply_json(screen_type="boss"), reply_json(options=[{"text": "A", "x": 784, "y": 5, "enabled": True}], pick=0),
    reply_json(options=[{"text": "A", "x": 5, "y": -1, "enabled": True}], pick=0), reply_json(options=[{"text": "A"}], pick=0),
    reply_json(options=[{"text": "A", "x": 5, "y": 5, "enabled": "no"}], pick=0)])
def test_unusable_replies_are_rejected(text):
    with pytest.raises(BadReply):
        parse_reply(text, 784, 448)


@pytest.mark.parametrize("first", [
    message("garbage"), message("{}", stop="refusal"), anthropic.APITimeoutError(REQ),
    status_error(anthropic.RateLimitError, 429), status_error(anthropic.InternalServerError, 529)])
def test_retries_once_with_the_fallback_model(make_cfg, first):
    cfg = make_cfg()
    client, _, decide = ask(cfg, first, message(reply_json()))
    assert decide().pick == 1
    assert client.models == [cfg.model, cfg.fallback_model]


def test_two_failures_give_up_and_no_retry_after_the_deadline(make_cfg):
    client, _, decide = ask(make_cfg(), message("x"), message("x"))
    with pytest.raises(CallFailed):
        decide()
    client, _, decide = ask(make_cfg(), message("x"), left=-1)
    with pytest.raises(CallFailed):
        decide()
    assert len(client.models) == 1


def test_network_loss_and_bad_key(make_cfg):
    with pytest.raises(NetworkDown):
        ask(make_cfg(), anthropic.APIConnectionError(request=REQ))[2]()
    with pytest.raises(LimitReached):
        ask(make_cfg(), status_error(anthropic.AuthenticationError, 401))[2]()


def test_cost_comes_from_usage_and_is_logged(make_cfg):
    cfg = make_cfg()
    _, claude, decide = ask(cfg, message(reply_json()))
    decide()
    assert claude._budget.usd == pytest.approx((1000 * .1 + 1000 * .125 + 1000 * .01 + 100 * .5) / 1e6)
    row = json.loads((cfg.game_dir / "logs/calls.jsonl").read_text("utf-8"))
    assert row["screen_type"] == "choice" and row["usd"] == pytest.approx(claude._budget.usd)


def test_hard_limits(make_cfg):
    now = [0.0]
    b = Budget(make_cfg(max_calls_per_hour=2), lambda: now[0])
    b.take(), b.take()
    with pytest.raises(LimitReached):
        b.take()
    now[0] = 3601
    b.take()
    b.usd = 1.0
    with pytest.raises(LimitReached):
        b.take()


def test_explore_prefers_new_options_across_restarts(make_cfg):
    cfg = make_cfg(policy="explore")
    a, b = Option("Open it!", Point(.2, .5)), Option("Leave", Point(.8, .5))
    p = Picker(cfg, random)
    assert p.pick((a, b), b) == a
    p.picked((a, b), a)
    again = Option("open it", Point(.8, .5)), Option("Leave", Point(.2, .5))
    assert Picker(cfg, random).pick(again, None).text == "Leave"


def test_first_and_goal(make_cfg):
    a, b = Option("A", Point(.2, .5)), Option("B", Point(.8, .5))
    assert Picker(make_cfg(policy="first"), random).pick((a, b), b) == a
    assert Picker(make_cfg(policy="goal: be kind"), random).pick((a, b), b) == b


def test_all_locked_needs_no_pick():
    d = parse_reply(reply_json(options=[{"text": "A", "x": 5, "y": 5, "enabled": False}], pick=None), 784, 448)
    assert not d.options[0].enabled and d.pick is None


@pytest.mark.parametrize("policy", ["first", "random", "explore"])
def test_locked_options_are_never_picked(make_cfg, policy):
    locked, b, c = (Option("A", Point(.2, .5), False), Option("B", Point(.5, .5)), Option("C", Point(.8, .5)))
    picker = Picker(make_cfg(policy=policy), random.Random(1))
    assert all(picker.pick((locked, b, c), locked) in (b, c) for _ in range(30))


def test_explore_takes_an_option_once_it_unlocks(make_cfg):
    locked, b = Option("A", Point(.2, .5), False), Option("B", Point(.8, .5))
    picker = Picker(make_cfg(policy="explore"), random.Random(1))
    picker.picked((locked, b), picker.pick((locked, b), b))
    unlocked = Option("A", Point(.2, .5))
    assert picker.pick((unlocked, b), b) == unlocked


def test_parse_swipe():
    a = parse_reply(reply_json(screen_type="qte", options=[], pick=None, action=SWIPE), 784, 448).action
    assert (a.kind, a.at, a.to) == ("swipe", Point(.5, .25), Point(.5, .75))


@pytest.mark.parametrize("bad", [{"to_y": 448}, {"kind": "dance"}, {"kind": "key", "key": "any"}])
def test_unusable_actions_are_rejected(bad):
    with pytest.raises(BadReply):
        parse_reply(reply_json(screen_type="qte", options=[], pick=None, action=SWIPE | bad), 784, 448)


def test_goal_does_not_repeat_a_pick_in_the_same_run(make_cfg):
    a, b = Option("Fight", Point(.2, .5)), Option("Run", Point(.8, .5))
    picker = Picker(make_cfg(policy="goal: survive"), random)
    assert picker.pick((a, b), a) == a
    picker.picked((a, b), a)
    assert picker.pick((a, b), a) == b
    picker.picked((a, b), b)
    assert picker.pick((a, b), a) == a
