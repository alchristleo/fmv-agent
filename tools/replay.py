"""Run local detection on a recorded video. No API calls.

--labels is a CSV with one "start,end" line in seconds per choice screen.
Without it the tool only lists triggers. Every trigger frame is saved to logs/replay/.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmv.config import load
from fmv.detector import Detector, Scene


def triggers(video: Path, detector: Detector, cfg, labels):
    """Yield (seconds, frame, score), following the agent: cooldown, then ignore the same screen."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise SystemExit(f"Cannot read {video}")
    every, n, quiet_until, handled = fps / cfg.sample_fps, 0, 0.0, None
    next_sample = 0.0
    while cap.grab():
        t = n / fps
        n += 1
        if n - 1 < next_sample:
            continue
        next_sample += every
        frame = cap.retrieve()[1]
        likely = detector.observe(frame)
        if handled is not None and handled.gone(frame, cfg.changed_threshold):
            handled = None
        if likely and handled is None and t >= quiet_until:
            quiet_until, handled = t + cfg.cooldown_s, Scene.of(frame, detector.points)
            yield t, frame, detector.score
            if labels and not any(start <= t <= end for start, end in labels):
                detector.ignore(frame)     # what the agent does when Claude says no
    triggers.seconds = n / fps


def score(found: list[float], labels: list[tuple[float, float]], seconds: float) -> dict:
    delays = [min(hits) - start for start, end in labels if (hits := [t for t in found if start <= t <= end])]
    false = [t for t in found if not any(start <= t <= end for start, end in labels)]
    return {"choices": len(labels), "detected": len(delays), "false_alarms": len(false),
            "false_alarms_per_hour": len(false) * 3600 / seconds, "delays": sorted(delays)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--game")
    ap.add_argument("--labels", type=Path)
    args = ap.parse_args()
    cfg = load(args.game)
    out = cfg.game_dir / "logs" / "replay"
    out.mkdir(parents=True, exist_ok=True)
    found, labels = [], []
    if args.labels:
        with args.labels.open(newline="") as f:
            labels = [(float(a), float(b)) for a, b in csv.reader(f)]
    for t, frame, s in triggers(args.video, Detector(cfg), cfg, labels):
        found.append(t)
        cv2.imwrite(str(out / f"{args.video.stem}-{t:08.2f}.jpg"), frame)
        print(f"trigger at {t:8.2f}s  score {s:.2f}")
    print(f"{len(found)} triggers in {triggers.seconds / 60:.1f} min")
    if labels:
        r = score(found, labels, triggers.seconds)
        print(f"detected {r['detected']}/{r['choices']} choices, "
              f"{r['false_alarms']} false alarms ({r['false_alarms_per_hour']:.1f} per hour)")
        if r["delays"]:
            print(f"delay: median {r['delays'][len(r['delays']) // 2]:.2f}s, worst {r['delays'][-1]:.2f}s")


if __name__ == "__main__":
    main()
