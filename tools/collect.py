"""Save example frames. F7 saves a choice screen, F8 saves a normal frame, F10 quits."""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmv import win
from fmv.capture import Capture
from fmv.config import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game")
    ap.add_argument("--list-windows", action="store_true", help="print all window titles and exit")
    args = ap.parse_args()
    win.set_dpi_aware()
    if args.list_windows:
        print("\n".join(sorted(set(win.window_titles()))))
        return
    cfg = load(args.game)
    capture = Capture(win.Window(cfg.window_title))

    def save(label):
        frame = capture.grab()
        if frame is None:
            print("The window is minimized")
            return
        folder = cfg.game_dir / "examples" / label
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1000000000 // 1000000:03d}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"{label}: {len(list(folder.glob('*.jpg')))} saved")

    stop = threading.Event()
    win.Hotkeys({"f7": lambda: save("choice"), "f8": lambda: save("normal"), "f10": stop.set})
    print("F7 = choice, F8 = normal, F10 = quit")
    while not stop.wait(0.2):
        pass
    capture.close()


if __name__ == "__main__":
    main()
