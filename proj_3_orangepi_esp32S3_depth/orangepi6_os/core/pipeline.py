import time
import threading
import cv2


class VisionPipeline:
    """Single shared AI + JPEG worker that only runs when camera delivers a new frame."""

    def __init__(self, camera, ai_manager, jpeg_quality: int = 80):
        self.camera = camera
        self.ai_manager = ai_manager
        self.jpeg_quality = jpeg_quality

        self.running = False
        self.thread = None
        self.ai_fps = 0.0
        self.encode_ms = 0.0
        self.frame_kb = 0.0
        self.total_frames = 0

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg = None
        self._latest_id = 0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        last_cam_id = 0
        frame_count = 0
        start_time = time.time()

        while self.running:
            frame, last_cam_id = self.camera.get_frame_if_new(last_cam_id, timeout=0.5)
            if frame is None:
                continue

            try:
                annotated = self.ai_manager.process_frame(frame)
                t_enc = time.perf_counter()
                ret, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                self.encode_ms = round((time.perf_counter() - t_enc) * 1000.0, 1)
                if not ret:
                    continue
            except Exception as e:
                print(f"[VisionPipeline] Loi xu ly frame: {e}")
                continue

            jpg_bytes = jpeg.tobytes()
            self.frame_kb = round(len(jpg_bytes) / 1024.0, 1)
            with self._cond:
                self._latest_jpeg = jpg_bytes
                self._latest_id += 1
                self._cond.notify_all()

            frame_count += 1
            self.total_frames += 1
            elapsed = time.time() - start_time
            if elapsed >= 1.0:
                self.ai_fps = round(frame_count / elapsed, 1)
                frame_count = 0
                start_time = time.time()

    def mjpeg_stream(self):
        last_id = 0
        while self.running:
            with self._cond:
                if self._latest_id == last_id:
                    self._cond.wait(timeout=0.5)
                if self._latest_jpeg is None or self._latest_id == last_id:
                    continue
                jpg_bytes = self._latest_jpeg
                last_id = self._latest_id

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
            )

    def get_stats(self) -> dict:
        return {
            "ai_fps": self.ai_fps,
            "cam_fps": self.camera.actual_fps if self.camera else 0.0,
            "cam_source": getattr(self.camera, "source_name", "Unknown") if self.camera else "None",
            "cam_connected": getattr(self.camera, "connected", False) if self.camera else False,
            "cam_client": getattr(self.camera, "client_addr", None) if self.camera else None,
            "encode_ms": self.encode_ms,
            "frame_kb": self.frame_kb,
            "total_frames": self.total_frames,
        }

    def stop(self):
        self.running = False
        with self._cond:
            self._cond.notify_all()
        if self.thread:
            self.thread.join(timeout=1.5)
