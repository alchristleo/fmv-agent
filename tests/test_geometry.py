import pytest

from fmv.geometry import Point, Rect, clickable, to_screen


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("origin", [(0, 0), (1141, 201), (-1920, -300)])
def test_click_lands_on_same_spot_at_any_scale_and_monitor(scale, origin):
    w, h = int(1280 * scale), int(720 * scale)
    x, y = to_screen(Point(0.25, 0.5), Rect(*origin, w, h))
    assert (x, y) == (origin[0] + w // 4, origin[1] + h // 2)


def test_click_never_leaves_the_content_area():
    assert to_screen(Point(0.99999, 0.99999), Rect(-100, 50, 10, 10)) == (-91, 59)


def test_no_click_zone():
    zones = [[0.0, 0.0, 0.08, 0.12]]
    assert not clickable(Point(0.03, 0.05), zones)
    assert clickable(Point(0.3, 0.8), zones)
    assert not clickable(Point(1.0, 0.5), [])
    assert not clickable(Point(-0.01, 0.5), [])
