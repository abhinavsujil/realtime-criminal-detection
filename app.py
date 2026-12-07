import argparse
import cv2

from alerts import AlertManager
from camera import VideoStream
from recognizer import WatchlistMatcher


def parse_source(raw):
    return int(raw) if raw.isdigit() else raw


def main():
    parser = argparse.ArgumentParser(description="Real-time watchlist detection pipeline")
    parser.add_argument("--source", default="0", help="Camera index or video file path")
    parser.add_argument("--watchlist", default="watchlist", help="Directory of subject folders")
    parser.add_argument("--threshold", type=float, default=18.0, help="Max LBPH Chi-Square distance for a match")
    parser.add_argument("--cooldown", type=int, default=10, help="Seconds between repeat alerts")
    parser.add_argument("--headless", action="store_true", help="Run without GUI preview window")
    args = parser.parse_args()

    matcher = WatchlistMatcher(args.watchlist, max_distance=args.threshold)
    alerts = AlertManager(cooldown_sec=args.cooldown)
    stream = VideoStream(parse_source(args.source)).start()

    print(f"Loaded {len(matcher.templates)} watchlist template(s). Press 'q' to quit.")
    try:
        while not stream.stopped:
            frame = stream.read(timeout=1.0)
            if frame is None:
                continue

            detections = matcher.scan_frame(frame)
            for det in detections:
                x, y, w, h = det["box"]
                color = (0, 0, 255) if det["matched"] else (0, 200, 0)
                text = f"{det['label']} ({det['score']:.2f})"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    text,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                if det["matched"]:
                    alerts.trigger(det["label"], det["score"], frame)

            if not args.headless:
                cv2.imshow("Watchlist Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.stop()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
