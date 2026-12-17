import cv2
import numpy as np
import pytest

from fmv.chapter_map import ChapterMap, Templates

W, H = 1280, 720
LOCK_X, CARD = 526, (340, 300, 92, 56)
TRUNK_X = LOCK_X - 70


def lock(img, x, y):
    cv2.ellipse(img, (x, y - 4), (5, 6), 0, 180, 360, (120, 220, 250), 2)
    cv2.rectangle(img, (x - 7, y - 3), (x + 7, y + 8), (120, 220, 250), -1)
    cv2.circle(img, (x, y + 2), 2, (20, 40, 60), -1)


def branches(img, card, rows):
    x, y, w, h = card
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 90, 160), -1)
    cv2.line(img, (TRUNK_X, min(rows)[0]), (TRUNK_X, max(rows)[0]), (230, 230, 230), 1)
    for at, kind in rows:
        if kind == "padlock":
            lock(img, LOCK_X, at)
        else:
            cv2.circle(img, (LOCK_X, at), 9, (180, 130, 250), -1)
        for dash in range(TRUNK_X, LOCK_X + 70 if kind == "seen" else LOCK_X - 12, 14):
            cv2.line(img, (dash, at), (dash + 7, at), (230, 230, 230), 1)


@pytest.fixture
def chapter(tmp_path):
    empty = np.full((H, W, 3), 60, np.uint8)
    sample = empty.copy()
    lock(sample, 100, 100)
    for name in ("padlock", "skip", "playing", "back"):
        cv2.imwrite(str(tmp_path / f"{name}.png"), sample[89:112, 91:110])
    return empty, ChapterMap([empty], Templates(tmp_path))


def test_counts_the_padlock_from_the_top_of_its_own_card(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, (340, 60, 92, 56), [(50, "seen"), (130, "seen")])       # another card above, all seen
    branches(view, CARD, [(228, "seen"), (328, "seen"), (428, "padlock")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen) == (2, 1)
    assert found.card.y == pytest.approx(328 / H, abs=0.02)


def test_a_branch_without_a_padlock_is_unseen_when_its_line_stops(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, CARD, [(228, "stops"), (328, "seen"), (428, "seen")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen) == (0, 1)


def test_a_padlock_and_a_stopped_line_on_one_card(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, CARD, [(228, "seen"), (328, "stops"), (428, "padlock")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen) == (1, 2)


def test_nothing_unseen(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, CARD, [(228, "seen"), (428, "seen")])
    assert reader.branches(view) == []


def test_a_flat_picture_has_no_symbols(chapter):
    _, reader = chapter
    assert reader._templates.find("padlock", np.zeros((H, W, 3), np.uint8)) == []


def test_tells_the_map_from_a_scene(chapter):
    empty, reader = chapter
    assert reader.shown(empty)
    assert not reader.shown(np.full((H, W, 3), 140, np.uint8))


def eye(img, x, y):
    cv2.ellipse(img, (x, y), (16, 8), 0, 0, 360, (190, 225, 255), 2)
    cv2.circle(img, (x, y), 4, (190, 225, 255), -1)


def test_markers_are_found_over_any_picture_and_plain_texture_is_not(chapter, tmp_path):
    sample = np.full((60, 60, 3), 40, np.uint8)
    eye(sample, 30, 30)
    cv2.imwrite(str(tmp_path / "marker.png"), sample[17:44, 10:51])
    templates = Templates(tmp_path)
    scene = np.full((H, W, 3), (40, 80, 120), np.uint8)
    scene[:, ::40] = (70, 110, 150)
    assert templates.markers(scene) == []
    for x, y in ((300, 200), (800, 200), (300, 500)):
        eye(scene, x, y)
    found = templates.markers(scene)
    assert [(round(p.x * W / 10), round(p.y * H / 10)) for p in found] == [(30, 20), (80, 20), (30, 50)]


def test_sees_where_the_drawing_leaves_the_view(chapter):
    empty, reader = chapter
    view = empty.copy()
    assert reader.leaves(view) == set()
    for x in range(640, W, 14):
        cv2.line(view, (x, 300), (x + 7, 300), (230, 230, 230), 1)
    assert reader.leaves(view) == {(1, 0)}


def test_counts_from_the_visible_end_when_the_branches_are_taller_than_the_view(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, CARD, [(-40, "seen"), (228, "seen"), (328, "padlock"), (428, "seen")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen, found.whole) == (-2, 1, False)
    view = empty.copy()
    branches(view, CARD, [(228, "seen"), (328, "padlock"), (760, "seen")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen, found.whole) == (1, 1, False)


def test_a_traced_map_finds_the_card_of_a_padlock_however_far_away(chapter, tmp_path):
    empty, _ = chapter
    reader = ChapterMap([empty], Templates(tmp_path), trace=True)
    view = empty.copy()
    card = (120, 300, 92, 56)                                   # much further left than a fixed map allows
    branches(view, card, [(228, "seen"), (328, "padlock"), (428, "seen")])
    (found,) = reader.branches(view)
    assert (found.rank, found.unseen) == (1, 1)
    assert found.card.x == pytest.approx((120 + 46) / W, abs=0.01)


def test_a_sparkling_backdrop_is_not_a_moved_map(chapter):
    empty, reader = chapter
    view = empty.copy()
    branches(view, CARD, [(228, "seen"), (328, "padlock")])
    sparkle = view.copy()
    cv2.circle(sparkle, (1100, 650), 30, (90, 90, 90), -1)
    sparkle[::7, ::5] += 3
    assert reader.same_view(view, sparkle)
    assert not reader.same_view(view, np.roll(view, 200, axis=1))


def test_a_symbol_can_have_a_second_picture_for_other_lighting(tmp_path):
    dark, bright = np.full((H, W, 3), 40, np.uint8), np.full((H, W, 3), 230, np.uint8)
    cv2.circle(dark, (300, 300), 8, (250, 250, 250), 2)
    cv2.circle(bright, (300, 300), 8, (200, 200, 200), 2)
    for name in ("padlock", "skip", "playing"):
        cv2.imwrite(str(tmp_path / f"{name}.png"), dark[290:311, 290:311])
    cv2.imwrite(str(tmp_path / "back.png"), dark[290:311, 290:311])
    templates = Templates(tmp_path)
    assert templates.find("back", dark) and not templates.find("back", bright)
    cv2.imwrite(str(tmp_path / "back-bright.png"), bright[290:311, 290:311])
    assert Templates(tmp_path).find("back", bright)
