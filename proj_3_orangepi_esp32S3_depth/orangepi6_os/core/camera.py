import cv2
import numpy as np
import socket
import struct
import time
import threading


class USBCamera:
    def __init__(self, device_id=3, width=1280, height=720, fps=30):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.target_fps = fps
        self.source_name = f"USB /dev/video{device_id}"
        self.connected = True
        self.client_addr = None

        self.cap = cv2.VideoCapture(self.device_id, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        if not self.cap.isOpened():
            raise RuntimeError(f"Khong the mo camera tai /dev/video{self.device_id}")

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.frame = None
        self.frame_id = 0
        self.running = False
        self.actual_fps = 0.0
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        frame_count = 0
        start_time = time.time()
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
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

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def get_frame_if_new(self, last_id: int, timeout: float = 0.5):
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
            self.thread.join(timeout=1.0)
        self.cap.release()


class ESP32TCPCamera:
    """TCP server receiving [4-byte uint32 big-endian length][JPEG bytes] from ESP32-S3."""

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
        print(f"[ESP32TCPCamera] Dang lang nghe ESP32-S3 tai {self.host}:{self.port} ...")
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
            print(f"[ESP32TCPCamera] ESP32-S3 da ket noi tu {self.client_addr}")

            frame_count = 0
            start_time = time.time()
            try:
                while self.running:
                    hdr = self._recv_exact(conn, 4)
                    if hdr is None:
                        break
                    (length,) = struct.unpack("!I", hdr)
                    if length == 0 or length > self.max_frame_bytes:
                        print(f"[ESP32TCPCamera] Kich thuoc frame khong hop le: {length}")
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
            except (socket.timeout, ConnectionResetError, BrokenPipeError, OSError) as e:
                print(f"[ESP32TCPCamera] Mat ket noi ESP32-S3 ({self.client_addr}): {e}")
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
                self._client_sock = None
                self.connected = False
                self.client_addr = None
                self.actual_fps = 0.0
                print("[ESP32TCPCamera] Dang cho ESP32-S3 ket noi lai...")

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def get_frame_if_new(self, last_id: int, timeout: float = 0.5):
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
