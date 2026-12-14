"""
Lightweight HTTP Range video server chạy trên Windows PC.
Phát trực tiếp file video (.mp4) trong thư mục video/ sang Orange Pi 6 NPU mà không cần copy file nặng.
"""
import os
import re
import sys
import socket
import urllib.parse
import urllib.request
import json
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video")
PORT = 8090
OPI6_API = "http://192.168.1.11:8000/video_url"


def get_lan_ip(target_host="192.168.1.11"):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target_host, 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


class RangeVideoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[PC Stream] {self.address_string()} - {fmt % args}")

    def do_GET(self):
        rel = urllib.parse.unquote(self.path.lstrip("/"))
        fpath = os.path.abspath(os.path.join(VIDEO_DIR, rel))
        if not fpath.startswith(os.path.abspath(VIDEO_DIR)) or not os.path.isfile(fpath):
            self.send_error(404, "Video not found")
            return

        file_size = os.path.getsize(fpath)
        range_hdr = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = 200

        if range_hdr:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), file_size - 1)
                status = 206

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        try:
            with open(fpath, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def notify_opi6(video_url: str):
    time.sleep(0.6)
    data = json.dumps({"url": video_url}).encode("utf-8")
    req = urllib.request.Request(OPI6_API, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            print(f"[PC Stream] Da ket noi Orange Pi 6 OK! ({resp.status})")
            print("[PC Stream] Mo trinh duyet / iPad: http://192.168.1.11:8000")
    except Exception as e:
        print(f"[PC Stream] Chua gui duoc lenh toi Orange Pi 6 ({e}).")
        print("            Hay dam bao ban da chay .\\deploy.ps1 -Run tren Orange Pi 6 truoc!")


def main():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".avi", ".mkv", ".mov")))
    if not files:
        print(f"Khong tim thay file video nao trong {VIDEO_DIR}")
        sys.exit(1)

    chosen = sys.argv[1] if len(sys.argv) > 1 else files[0]
    if chosen not in files:
        print(f"Khong thay '{chosen}'. Cac file hien co: {files}")
        sys.exit(1)

    lan_ip = get_lan_ip()
    url = f"http://{lan_ip}:{PORT}/{urllib.parse.quote(chosen)}"
    size_mb = os.path.getsize(os.path.join(VIDEO_DIR, chosen)) / (1024 * 1024)
    print("============================================================")
    print(f"PC Video Stream : {chosen} ({size_mb:.1f} MB)")
    print(f"Stream URL      : {url}")
    print("Khong ton dung luong Orange Pi 6! Nhan Ctrl+C de dung.")
    print("============================================================")

    threading.Thread(target=notify_opi6, args=(url,), daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), RangeVideoHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung PC Video Stream.")


if __name__ == "__main__":
    main()
