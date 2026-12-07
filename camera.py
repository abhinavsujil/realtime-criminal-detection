import queue
import threading
import time
import cv2


class VideoStream:
    """Threaded frame grabber that keeps only the latest frames to avoid queue lag."""

    def __init__(self, source=0, queue_size=2):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        self.frames = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self._thread = threading.Thread(target=self._reader, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _reader(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            if not ok:
                self.stopped = True
                break

            if self.frames.full():
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass

            self.frames.put(frame)

    def read(self, timeout=1.0):
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self.stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()
