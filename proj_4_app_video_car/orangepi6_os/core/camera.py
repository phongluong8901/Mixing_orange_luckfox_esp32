import os
import cv2
import numpy as np
import socket
import struct
import time
import threading


class ESP32TCPCamera:
    """TCP server nhận [4-byte uint32 big-endian length][JPEG bytes] từ ESP32-S3."""

    def __init__(self, host="0.0.0.0", port=9001, max_frame_bytes=2 * 1024 * 1024):
        self.host = host
        self.port = port
        self.max_frame_bytes = max_frame_bytes
        self.source_name = f"ESP32-S3 TCP :{port}"

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.frame = None
        self.frame_id = 0
        self.running = False
        self.actual_fps = 0.0
        self.connected = False
        self.client_addr = None
        self.thread = None
        self._server_sock = None
        self._client_sock = None

    def start(self):
        self.running = True
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(1)
        self._server_sock.settimeout(1.0)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        print(f"[ESP32TCPCamera] Lang nghe ESP32-S3 tai {self.host}:{self.port} ...")
        return self

    def _recv_exact(self, conn: socket.socket, n: int):
        buf = bytearray(n)
        view = memoryview(buf)
        received = 0
        while received < n and self.running:
            chunk = conn.recv(n - received)
            if not chunk:
                return None
            view[received:received + len(chunk)] = chunk
            received += len(chunk)
        return bytes(buf) if received == n else None

    def _serve(self):
        while self.running:
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            self._client_sock = conn
            conn.settimeout(5.0)
            self.connected = True
            self.client_addr = f"{addr[0]}:{addr[1]}"
            print(f"[ESP32TCPCamera] ESP32-S3 ket noi: {self.client_addr}")

            frame_count = 0
            start_time = time.time()
            try:
                while self.running:
                    hdr = self._recv_exact(conn, 4)
                    if hdr is None:
                        break
                    (length,) = struct.unpack("!I", hdr)
                    if length == 0 or length > self.max_frame_bytes:
                        break
                    payload = self._recv_exact(conn, length)
                    if payload is None:
                        break
                    arr = np.frombuffer(payload, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    with self.cond:
                        self.frame = frame
                        self.frame_id += 1
                        self.cond.notify_all()
                    frame_count += 1
                    elapsed = time.time() - start_time
                    if elapsed >= 1.0:
                        self.actual_fps = round(frame_count / elapsed, 1)
                        frame_count = 0
                        start_time = time.time()
            except Exception as e:
                print(f"[ESP32TCPCamera] Mat ket noi ({self.client_addr}): {e}")
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
                self._client_sock = None
                self.connected = False
                self.client_addr = None
                self.actual_fps = 0.0

    def get_frame_if_new(self, last_id: int, timeout: float = 0.25):
        with self.cond:
            if self.frame_id == last_id:
                self.cond.wait(timeout=timeout)
            if self.frame is None or self.frame_id == last_id:
                return None, last_id
            return self.frame.copy(), self.frame_id

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        for s in (self._client_sock, self._server_sock):
            if s:
                try:
                    s.close()
                except OSError:
                    pass
        if self.thread:
            self.thread.join(timeout=1.5)


class VideoFileSource:
    """Phát lặp video dashcam (.mp4/.avi hoặc HTTP URL) để test AI xe cộ + 3D FSD."""

    def __init__(self):
        self.lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.video_path = None
        self.video_name = None
        self.cap = None
        self.frame = None
        self.frame_id = 0
        self.running = False
        self.paused = False
        self.actual_fps = 0.0
        self.source_fps = 24.0
        self.playback_speed = 1.0
        self.total_frames = 0
        self.cur_frame = 0
        self.thread = None

    def load(self, path: str):
        # Mở VideoCapture mới trước khi khóa để không block luồng đọc
        new_cap = cv2.VideoCapture(path)
        if not new_cap.isOpened():
            raise RuntimeError(f"Khong the mo video: {path}")
        fps = new_cap.get(cv2.CAP_PROP_FPS)
        src_fps = fps if (fps and 5.0 <= fps <= 65.0) else 24.0
        total_f = int(new_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        with self._cap_lock:
            old_cap = self.cap
            self.cap = new_cap
            self.video_path = path
            self.video_name = os.path.basename(path)
            self.source_fps = src_fps
            self.total_frames = max(0, total_f)
            self.cur_frame = 0
            self.paused = False
            if old_cap is not None:
                old_cap.release()

        with self.cond:
            self.cond.notify_all()
        print(f"[VideoFileSource] Da nap video: {self.video_name} ({self.source_fps:.1f} FPS, {self.total_frames} frames)")

    def seek(self, ratio: float):
        ratio = max(0.0, min(0.995, float(ratio)))
        with self._cap_lock:
            if self.cap is not None and self.total_frames > 0:
                target = int(ratio * self.total_frames)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self.cur_frame = target

    def seek_delta(self, delta_s: float):
        with self._cap_lock:
            if self.cap is not None and self.total_frames > 0:
                step = int(float(delta_s) * max(1.0, self.source_fps))
                target = max(0, min(self.total_frames - 1, self.cur_frame + step))
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self.cur_frame = target

    def set_speed(self, speed: float):
        self.playback_speed = float(max(0.5, min(2.0, speed)))

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        frame_count = 0
        t0 = time.time()
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            t_frame = time.perf_counter()
            with self._cap_lock:
                if self.cap is None:
                    ret, frame = False, None
                    has_cap = False
                else:
                    has_cap = True
                    ret, frame = self.cap.read()
                    if not ret:
                        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                            self.cap.release()
                            self.cap = cv2.VideoCapture(self.video_path)
                    elif self.source_fps > 35.0:
                        # Video 50/60fps 1080p: bo 2 frame xen ke (~16-20 FPS dung toc do 1x, giam tai giai ma CPU)
                        self.cap.grab()
                        self.cap.grab()
                    if ret:
                        self.cur_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or self.cur_frame)
                base_dt = (3.0 / self.source_fps) if self.source_fps > 35.0 else (1.0 / max(5.0, min(25.0, self.source_fps)))
                target_dt = base_dt / max(0.5, self.playback_speed)

            if not has_cap:
                time.sleep(0.05)
                continue
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            # Resize về max width 640 để NPU + JPEG encode cực nhanh
            h, w = frame.shape[:2]
            if w > 640:
                nh = int(h * 640 / w)
                frame = cv2.resize(frame, (640, nh), interpolation=cv2.INTER_AREA)

            with self.cond:
                self.frame = frame
                self.frame_id += 1
                self.cond.notify_all()

            frame_count += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                self.actual_fps = round(frame_count / elapsed, 1)
                frame_count = 0
                t0 = time.time()

            spent = time.perf_counter() - t_frame
            if spent < target_dt:
                time.sleep(target_dt - spent)

    def get_frame_if_new(self, last_id: int, timeout: float = 0.25):
        with self.cond:
            if self.frame_id == last_id:
                self.cond.wait(timeout=timeout)
            if self.frame is None or self.frame_id == last_id:
                return None, last_id
            return self.frame.copy(), self.frame_id

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.thread:
            self.thread.join(timeout=1.5)
        with self._cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None


class MultiSourceManager:
    """Chuyển đổi linh hoạt giữa ESP32-S3 Camera, Video Dashcam Upload, và Chế độ Mô phỏng (SIM)."""

    def __init__(self, esp32_host="0.0.0.0", esp32_port=9001, default_source="ESP32_TCP"):
        self.esp32 = ESP32TCPCamera(host=esp32_host, port=esp32_port).start()
        self.video = VideoFileSource().start()
        self.active_source = default_source.upper()  # ESP32_TCP | VIDEO | SIM
        self._last_ids = {"ESP32_TCP": 0, "VIDEO": 0}

    def set_source(self, src: str):
        src = src.upper()
        if src in ("ESP32_TCP", "VIDEO", "SIM"):
            self.active_source = src

    def load_video(self, path: str):
        self.video.load(path)
        self.active_source = "VIDEO"

    def toggle_pause(self):
        self.video.paused = not self.video.paused
        return self.video.paused

    def seek_video(self, ratio: float):
        self.video.seek(ratio)

    def seek_delta(self, delta_s: float):
        self.video.seek_delta(delta_s)

    def set_speed(self, speed: float):
        self.video.set_speed(speed)

    def get_next_frame(self, timeout: float = 0.25):
        src = self.active_source
        if src == "VIDEO":
            frame, new_id = self.video.get_frame_if_new(self._last_ids["VIDEO"], timeout=timeout)
            self._last_ids["VIDEO"] = new_id
            return frame
        if src == "ESP32_TCP":
            frame, new_id = self.esp32.get_frame_if_new(self._last_ids["ESP32_TCP"], timeout=timeout)
            self._last_ids["ESP32_TCP"] = new_id
            return frame
        time.sleep(0.05)
        return None

    def get_status(self) -> dict:
        fps = max(1.0, self.video.source_fps)
        dur_s = round(self.video.total_frames / fps, 1) if self.video.total_frames > 0 else 0.0
        pos_s = round(self.video.cur_frame / fps, 1) if self.video.total_frames > 0 else 0.0
        prog = round(self.video.cur_frame / self.video.total_frames, 4) if self.video.total_frames > 0 else 0.0
        return {
            "active_source": self.active_source,
            "esp32_connected": self.esp32.connected,
            "esp32_client": self.esp32.client_addr,
            "esp32_fps": self.esp32.actual_fps,
            "video_name": self.video.video_name,
            "video_fps": self.video.actual_fps,
            "video_paused": self.video.paused,
            "video_speed": self.video.playback_speed,
            "video_pos_s": pos_s,
            "video_dur_s": dur_s,
            "video_progress": prog,
        }

    def stop(self):
        self.esp32.stop()
        self.video.stop()
