"""Pure coordinate math. Points are fractions (0..1) of the content area unless named otherwise."""
from typing import NamedTuple


class Rect(NamedTuple):
    """Physical screen pixels. x and y are negative on monitors left of or above the primary."""
    x: int
    y: int
    w: int
    h: int


class Point(NamedTuple):
    x: float
    y: float


def to_screen(p: Point, content: Rect) -> tuple[int, int]:
    return (content.x + min(int(p.x * content.w), content.w - 1),
            content.y + min(int(p.y * content.h), content.h - 1))


def in_zone(p: Point, zone) -> bool:
    x0, y0, x1, y1 = zone
    return x0 <= p.x <= x1 and y0 <= p.y <= y1


def clickable(p: Point, no_click_zones) -> bool:
    return 0 <= p.x < 1 and 0 <= p.y < 1 and not any(in_zone(p, z) for z in no_click_zones)
