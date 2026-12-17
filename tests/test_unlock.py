import random

import numpy as np

from fmv.brain import Option
from fmv.chapter_map import Branch
from fmv.geometry import Point
from unlock import BranchDone, Card, LetTimerRun, Target, Unlocker

LOOK = np.random.default_rng(1).integers(0, 255, (40, 60, 3), np.uint8)
BRANCH = Branch(Point(.5, .5), LOOK, 0, 1, True)


class FakeMap:
    """Cells joined by lines. A frame holds its (column, row)."""

    def __init__(self, cells, unseen_at):
        self.cells, self.unseen_at = cells, unseen_at

    def branches(self, frame):
        return [BRANCH] if tuple(frame[0, :2]) == self.unseen_at else []

    def leaves(self, frame):
        x, y = frame[0, :2]
        return {(i, j) for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0)) if (x + i, y + j) in self.cells}

    def same_view(self, a, b):
        return bool((a == b).all())


TREE = {(x, 0) for x in range(-4, 5)} | {(2, 1), (2, 2), (3, 2), (-3, -1), (-3, -2)}


def unlocker(cells=TREE, unseen_at=None):
    u = Unlocker.__new__(Unlocker)
    u.map, u.cards, u.at, u.views = FakeMap(cells, unseen_at), [], (0, 0), []
    u.look = u.zoom_out = lambda: np.array([[*u.at, 0]], np.int16)

    def pan(dx, dy=0.0):
        u.at = (u.at[0] - int(np.sign(dx)), u.at[1] - int(np.sign(dy)))
        u.views.append(u.at)
        return u.look()

    u.pan = pan
    return u


def test_the_search_never_drags_into_empty_space():
    u = unlocker()
    assert u.next_branch() is None
    assert set(u.views) == TREE                 # everything on the map, and nothing else
    assert len(u.views) == 4 + 2 * (len(TREE) - 1)  # to the left end, then each step once there and once back


def test_the_search_reaches_every_part_of_the_map():
    for cell in TREE:
        assert unlocker(unseen_at=cell).next_branch() is not None


def test_a_card_that_offers_nothing_new_is_left_after_two_visits():
    u, visits = unlocker(), []
    u.learn_map = u.open_map = lambda *a: None
    u.next_branch = lambda: (BRANCH, card) if (card := u.record_of(BRANCH)).fails < 6 else None

    def visit(branch, card):
        visits.append(1)
        raise BranchDone("menu")

    u.visit = visit
    u.run()
    assert len(visits) == 2


def test_a_card_keeps_going_while_each_visit_tries_another_option():
    u, visits = unlocker(), []
    u.learn_map = u.open_map = lambda *a: None
    u.next_branch = lambda: (BRANCH, card) if (card := u.record_of(BRANCH)).fails < 6 else None

    def visit(branch, card):
        visits.append(1)
        if len(visits) <= 4:
            card.tried.append(Point(len(visits) / 10, .5))
        raise BranchDone("the new scene is over")

    u.visit = visit
    u.run()
    assert len(visits) == 6


def test_a_cancelled_click_does_not_count_as_tried(make_cfg):
    options = tuple(Option(t, Point(.5, y)) for t, y in (("head", .2), ("gun", .4), ("leg", .7)))
    target, card = Target(make_cfg(), random.Random(0)), Card(LOOK, (1, 1))
    target.aim(card, 1)
    assert target.pick(options, options[0]).text == "gun"
    renamed = tuple(Option(o.text + " marker", o.at) for o in options)     # Claude words it differently each time
    assert target.pick(renamed, renamed[0]).text == "gun marker"           # the first click was cancelled
    assert card.tried == []
    target.clicked()
    assert card.tried == [options[1].at]


def test_a_partly_visible_card_that_was_given_up_stays_given_up():
    u = unlocker()
    card = u.record_of(BRANCH)
    card.fails = 6
    assert u.record_of(BRANCH._replace(unseen=3, rank=-2, whole=False)).fails == 6


def test_when_every_option_was_taken_the_timer_is_left_to_run_out_once(make_cfg):
    import pytest
    options = tuple(Option(t, Point(x, .8)) for t, x in (("Welcome her", .25), ("Get flustered", .75)))
    target, card = Target(make_cfg(), random.Random(0)), Card(LOOK, (1, 1), tried=[o.at for o in options])
    target.aim(card, 1)
    with pytest.raises(LetTimerRun):
        target.pick(options, options[0])
    target.aim(card, 1)
    with pytest.raises(BranchDone):
        target.pick(options, options[0])


def test_the_search_starts_at_the_left_end_of_the_map():
    u = unlocker()
    left, right = BRANCH._replace(card=Point(.1, .5)), BRANCH._replace(card=Point(.9, .5))
    places = {(3, 0): [right], (-4, 0): [left]}
    u.map.branches = lambda frame: places.get(tuple(int(v) for v in frame[0, :2]), [])
    assert u.next_branch()[0] is left


def test_in_one_view_the_leftmost_card_comes_first():
    u = unlocker()
    left, right = BRANCH._replace(card=Point(.1, .5)), BRANCH._replace(card=Point(.9, .5), look=LOOK[::-1].copy())
    u.map.branches = lambda frame: [right, left]
    assert u.next_branch()[0] is left
