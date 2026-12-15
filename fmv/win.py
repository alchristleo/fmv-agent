"""Win32 access: window geometry, mouse, keyboard, hotkeys."""
import ctypes
import threading
import time
import winsound
from ctypes import wintypes as w

from .geometry import Rect
from .keys import KEYS

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.WindowFromPoint.argtypes = [w.POINT]
user32.WindowFromPoint.restype = w.HWND
user32.GetAncestor.argtypes = [w.HWND, w.UINT]
user32.GetAncestor.restype = w.HWND
user32.FindWindowW.argtypes = [w.LPCWSTR, w.LPCWSTR]
user32.FindWindowW.restype = w.HWND
user32.GetForegroundWindow.restype = w.HWND
for _name in ("IsWindow", "IsIconic", "SetForegroundWindow"):
    getattr(user32, _name).argtypes = [w.HWND]
dwmapi = ctypes.WinDLL("dwmapi")
DWMWA_EXTENDED_FRAME_BOUNDS = 9

EXTENDED_KEYS = {"left", "up", "right", "down"}


class WindowGone(Exception):
    pass


class _Mouse(ctypes.Structure):
    _fields_ = [("dx", w.LONG), ("dy", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", ctypes.c_void_p)]


class _Key(ctypes.Structure):
    _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", ctypes.c_void_p)]


class _Union(ctypes.Union):
    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class _Input(ctypes.Structure):
    _fields_ = [("type", w.DWORD), ("u", _Union)]


def set_dpi_aware() -> None:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)


def window_titles() -> list[str]:
    titles = []

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def visit(hwnd, _):
        buf = ctypes.create_unicode_buffer(512)
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextW(hwnd, buf, 512):
            titles.append(buf.value)
        return True

    user32.EnumWindows(visit, 0)
    return titles


def beep() -> None:
    winsound.MessageBeep(winsound.MB_ICONHAND)


def cursor() -> tuple[int, int]:
    p = w.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


class Window:
    def __init__(self, title: str):
        self.hwnd = user32.FindWindowW(None, title)
        if not self.hwnd:
            raise SystemExit(f"No window titled {title!r}. List titles: tools/collect.py --list-windows")
        if window_titles().count(title) > 1:
            print(f"WARNING: several windows are titled {title!r}. Close the others, or the wrong one may get the clicks.")

    def minimized(self) -> bool:
        if not user32.IsWindow(self.hwnd):
            raise WindowGone
        return bool(user32.IsIconic(self.hwnd))

    def content(self) -> Rect:
        size, origin = w.RECT(), w.POINT(0, 0)
        if not (user32.GetClientRect(w.HWND(self.hwnd), ctypes.byref(size))
                and user32.ClientToScreen(w.HWND(self.hwnd), ctypes.byref(origin))):
            raise WindowGone
        return Rect(origin.x, origin.y, size.right, size.bottom)

    def frame_origin(self) -> tuple[int, int]:
        """Top-left of the visible window frame. Windows Graphics Capture images start here."""
        r = w.RECT()
        dwmapi.DwmGetWindowAttribute(w.HWND(self.hwnd), DWMWA_EXTENDED_FRAME_BOUNDS,
                                     ctypes.byref(r), ctypes.sizeof(r))
        return r.left, r.top

    def to_front(self) -> bool:
        if user32.GetForegroundWindow() != self.hwnd:
            user32.keybd_event(0x12, 0, 0, 0)  # Windows only lets the input owner change focus.
            user32.SetForegroundWindow(self.hwnd)
            user32.keybd_event(0x12, 0, 2, 0)
            time.sleep(0.1)
        return user32.GetForegroundWindow() == self.hwnd

    def owns(self, x: int, y: int) -> bool:
        return user32.GetAncestor(user32.WindowFromPoint(w.POINT(x, y)), 2) == self.hwnd


class Input:
    """Sends input and remembers where it left the cursor, so other movement is the user's."""

    def __init__(self):
        self._cursor = cursor()

    def user_moved_mouse(self) -> bool:
        now = cursor()
        moved = max(abs(now[0] - self._cursor[0]), abs(now[1] - self._cursor[1])) > 3
        self._cursor = now
        return moved

    def move(self, x: int, y: int) -> None:
        user32.SetCursorPos(x, y)
        self._cursor = cursor()

    def click(self, x: int, y: int) -> None:
        self.move(x, y)
        time.sleep(0.05)
        self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0002))))
        time.sleep(0.05)
        self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0004))))

    def drag(self, start: tuple[int, int], end: tuple[int, int], seconds: float) -> None:
        """Hold the left button from start to end. The same point twice is a long press."""
        self.move(*start)
        time.sleep(0.05)
        self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0002))))
        try:
            steps = max(round(seconds / 0.015), 1)
            for i in range(1, steps + 1):
                time.sleep(seconds / steps)
                self.move(*(round(a + (b - a) * i / steps) for a, b in zip(start, end)))
        finally:
            self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0004))))

    def wheel(self, notches: int) -> None:
        user32.mouse_event(0x0800, 0, 0, (notches * 120) & 0xFFFFFFFF, 0)

    def pan(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        """Drag with movement events, for views that ignore a moved cursor. Holds still at the end, so nothing glides."""
        left, top, width, height = (user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))

        def move(x, y):
            user32.mouse_event(0xC001, round((x - left) * 65535 / (width - 1)),
                               round((y - top) * 65535 / (height - 1)), 0, 0)
            time.sleep(0.012)

        self.move(*start)
        time.sleep(0.1)
        self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0002))))
        try:
            for i in range(1, 41):
                move(*(a + (b - a) * i / 40 for a, b in zip(start, end)))
            for i in range(40):
                move(end[0] + i % 2, end[1])
        finally:
            self._send(_Input(0, _Union(mouse=_Mouse(flags=0x0004))))
            self._cursor = cursor()

    def press(self, key: str) -> None:
        vk = KEYS[key]
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = 0x0008 | (0x0001 if key in EXTENDED_KEYS else 0)
        self._send(_Input(1, _Union(key=_Key(scan=scan, flags=flags))))
        time.sleep(0.05)
        self._send(_Input(1, _Union(key=_Key(scan=scan, flags=flags | 0x0002))))
        time.sleep(0.05)

    @staticmethod
    def _send(event: _Input) -> None:
        user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))


class Hotkeys:
    """Global hotkeys on their own thread. Handlers run on that thread."""

    def __init__(self, handlers: dict):
        self._handlers = list(handlers.items())
        self._ready = threading.Event()
        self._failed = []
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait()
        if self._failed:
            raise SystemExit(f"Hotkeys already used by another program: {self._failed}")

    def _run(self):
        for i, (key, _) in enumerate(self._handlers):
            if not user32.RegisterHotKey(None, i, 0x4000, KEYS[key]):
                self._failed.append(key)
        self._ready.set()
        msg = w.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:
                self._handlers[msg.wParam][1]()
