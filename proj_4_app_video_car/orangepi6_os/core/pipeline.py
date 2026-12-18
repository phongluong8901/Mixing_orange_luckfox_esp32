import time
import threading
import cv2


class FSDPipeline:
    """Chạy FSD AI trên frame mới nhất và phát đồng thời RGB PiP + Mini Depth V2 stream."""

    def __init__(self, source_mgr, ai_manager, jpeg_quality: int = 78):
        self.source_mgr = source_mgr
        self.ai_manager = ai_manager
        self.jpeg_quality = jpeg_quality

        self.running = False
        self.thread = None
        self.ai_fps = 0.0
        self.encode_ms = 0.0
        self.total_frames = 0

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_rgb_jpg = None
        self._latest_depth_jpg = None
        self._latest_id = 0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        frame_count = 0
        t0 = time.time()
        while self.running:
            frame = self.source_mgr.get_next_frame(timeout=0.25)
            if frame is None:
                continue

            try:
                rgb_vis, depth_vis = self.ai_manager.process_frame(frame)
                t_enc = time.perf_counter()
                # Thu nho PiP ve 480px va nen JPEG 72 de giam 50% bang thong Wi-Fi -> xem cuc muot
                h, w = rgb_vis.shape[:2]
                if w > 480:
                    rgb_send = cv2.resize(rgb_vis, (480, int(h * 480 / w)), interpolation=cv2.INTER_AREA)
                else:
                    rgb_send = rgb_vis
                ok1, jpg1 = cv2.imencode(".jpg", rgb_send, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                ok2, jpg2 = False, None
                if (self.total_frames % 2 == 0) or (self._latest_depth_jpg is None):
                    depth_small = cv2.resize(depth_vis, (160, 90), interpolation=cv2.INTER_AREA)
                    ok2, jpg2 = cv2.imencode(".jpg", depth_small, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                self.encode_ms = round((time.perf_counter() - t_enc) * 1000.0, 1)
                if not ok1:
                    continue
                rgb_bytes = jpg1.tobytes()
                depth_bytes = jpg2.tobytes() if ok2 else None
            except Exception as e:
                print(f"[FSDPipeline] Loi xu ly frame: {e}")
                continue

            with self._cond:
                self._latest_rgb_jpg = rgb_bytes
                if depth_bytes:
                    self._latest_depth_jpg = depth_bytes
                self._latest_id += 1
                self._cond.notify_all()

            frame_count += 1
            self.total_frames += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                self.ai_fps = round(frame_count / elapsed, 1)
                frame_count = 0
                t0 = time.time()

    def mjpeg_stream(self, kind: str = "rgb"):
        last_id = 0
        while self.running:
            with self._cond:
                if self._latest_id == last_id:
                    self._cond.wait(timeout=0.4)
                if self._latest_id == last_id:
                    continue
                data = self._latest_rgb_jpg if kind == "rgb" else self._latest_depth_jpg
                if data is None:
                    continue
                last_id = self._latest_id

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
            )

    def get_stats(self) -> dict:
        return {
            "ai_fps": self.ai_fps,
            "encode_ms": self.encode_ms,
            "total_frames": self.total_frames,
            **self.source_mgr.get_status(),
        }

    def stop(self):
        self.running = False
        with self._cond:
            self._cond.notify_all()
        if self.thread:
            self.thread.join(timeout=1.5)
