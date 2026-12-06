import os
import socket
import struct
import threading
import time
import urllib.request
from ai_assistant import AIAssistant, load_dotenv
from npu_worker import SharedState, worker_loop
from web_server import web_loop

load_dotenv()

HOST = "0.0.0.0"
PORT = int(os.environ.get("STREAM_PORT", "9001"))
WEB_PORT = int(os.environ.get("WEB_PORT", "8080"))
# Tùy chọn: nếu đặt ESP32_STREAM_URL="http://<ESP32_IP>:81/stream", Luckfox sẽ
# chủ động kéo MJPEG từ ESP32-S3 thay vì chờ ESP32-S3 đẩy TCP vào cổng 9001.
ESP32_STREAM_URL = os.environ.get("ESP32_STREAM_URL", "").strip()


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
  buf = bytearray(n)
  view = memoryview(buf)
  received = 0
  while received < n:
    try:
      got = conn.recv_into(view[received:])
    except socket.timeout:
      return None
    if got == 0:
      return None
    received += got
  return bytes(buf)


def tcp_reader_loop(state: SharedState):
  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((HOST, PORT))
  srv.listen(2)
  print(
      f"[Luckfox] Dang cho luong camera (ESP32-S3 / PC) tai {HOST}:{PORT} ...",
      flush=True,
  )

  while state.running:
    conn, addr = srv.accept()
    try:
      conn.settimeout(5.0)
      conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    except OSError:
      pass
    print(f"[Luckfox] Camera ket noi tu {addr}", flush=True)
    try:
      while state.running:
        hdr = recv_exact(conn, 4)
        if not hdr:
          break
        (size,) = struct.unpack(">I", hdr)
        if size <= 0 or size > 4 * 1024 * 1024:
          break
        payload = recv_exact(conn, size)
        if not payload:
          break
        state.push_frame(payload)
    except OSError:
      pass
    finally:
      conn.close()
      print(f"[Luckfox] Camera {addr} ngat ket noi.", flush=True)

  srv.close()


def mjpeg_pull_loop(state: SharedState, url: str):
  print(f"[Luckfox] Che do HTTP MJPEG pull tu {url} ...", flush=True)
  while state.running:
    try:
      with urllib.request.urlopen(url, timeout=5) as resp:
        buf = bytearray()
        print(f"[Luckfox] Da ket noi MJPEG {url}", flush=True)
        while state.running:
          chunk = resp.read(4096)
          if not chunk:
            break
          buf.extend(chunk)
          start = buf.find(b"\xff\xd8")
          if start == -1:
            if len(buf) > 65536:
              buf.clear()
            continue
          end = buf.find(b"\xff\xd9", start + 2)
          if end != -1:
            jpg = bytes(buf[start : end + 2])
            del buf[: end + 2]
            state.push_frame(jpg)
    except Exception as e:
      print(f"[Luckfox] MJPEG pull loi ({e}), thu lai sau 1.5s...", flush=True)
      time.sleep(1.5)


if __name__ == "__main__":
  state = SharedState()
  assistant = AIAssistant(state)
  threading.Thread(
      target=web_loop, args=(state, HOST, WEB_PORT, assistant), daemon=True
  ).start()
  if ESP32_STREAM_URL:
    threading.Thread(
        target=mjpeg_pull_loop, args=(state, ESP32_STREAM_URL), daemon=True
    ).start()
  else:
    threading.Thread(target=tcp_reader_loop, args=(state,), daemon=True).start()
  threading.Thread(
      target=worker_loop, args=(state, assistant), daemon=True
  ).start()

  try:
    while True:
      time.sleep(1.0)
  except KeyboardInterrupt:
    state.stop()
