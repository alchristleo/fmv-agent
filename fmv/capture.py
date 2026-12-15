"""Latest frame of the window's content area as a BGR array."""
import threading

import mss
import numpy as np
from windows_capture import WindowsCapture

from .win import Window


class Capture:
    def __init__(self, window: Window):
        self._window = window
        self._frame = None
        self._first = threading.Event()
        self._control = self._mss = None
        try:
            self._start_wgc()
        except Exception as e:
            print(f"Windows Graphics Capture failed: {e}")
        if not self._first.wait(3):
            print("WARNING: using screen-area capture. Keep the game window uncovered.")
            self.close()
            self._control = None
            self._mss = mss.mss()

    def _start_wgc(self):
        cap = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=self._window.hwnd)

        @cap.event
        def on_frame_arrived(frame, control):
            self._frame = frame.frame_buffer.copy()
            self._first.set()

        @cap.event
        def on_closed():
            pass

        self._control = cap.start_free_threaded()

    def grab(self) -> np.ndarray | None:
        """None while minimized. Raises WindowGone once the window is closed."""
        if self._window.minimized():
            return None
        c = self._window.content()
        if c.w == 0 or c.h == 0:
            return None
        if self._mss:
            shot = self._mss.grab({"left": c.x, "top": c.y, "width": c.w, "height": c.h})
            return np.ascontiguousarray(np.asarray(shot)[:, :, :3])
        fx, fy = self._window.frame_origin()
        x, y = max(c.x - fx, 0), max(c.y - fy, 0)
        out = self._frame[y:y + c.h, x:x + c.w, :3]
        return np.ascontiguousarray(out) if out.size else None

    def close(self):
        if self._control:
            self._control.stop()
