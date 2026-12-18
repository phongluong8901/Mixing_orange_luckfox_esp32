"""
Lightweight HTTP Range video server chạy trên Windows PC + SSH Reverse Tunnel.
Phát trực tiếp file video (.mp4) trong thư mục video/ sang Orange Pi 6 NPU
mà KHÔNG cần copy file nặng và KHÔNG bị Windows Firewall chặn cổng 8090!
"""
import os
import re
import sys
import subprocess
import urllib.parse
import urllib.request
import json
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video")
PORT = 8090
OPI6_IP = "192.168.1.7"
OPI6_USER = "root"
OPI6_API = f"http://{OPI6_IP}:8000/video_url"


class RangeVideoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[PC Stream] {self.address_string()} - {fmt % args}")

    def do_GET(self):
        if self.path == "/list":
            files = sorted(f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".avi", ".mkv", ".mov")))
            body = json.dumps({"files": files}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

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
    time.sleep(1.5)
    data = json.dumps({"url": video_url}).encode("utf-8")
    req = urllib.request.Request(OPI6_API, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"[PC Stream] Da ket noi Orange Pi 6 OK! ({resp.status})")
            print(f"[PC Stream] Mo trinh duyet / iPad: http://{OPI6_IP}:8000")
    except Exception as e:
        print(f"[PC Stream] Chua gui duoc lenh toi Orange Pi 6 ({e}).")
        print("            Hay dam bao ban da chay .\\deploy.ps1 -Run o Cua so 1 truoc!")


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

    # Dung SSH Reverse Tunnel (127.0.0.1:8090 tren Orange Pi 6 -> 127.0.0.1:8090 tren PC)
    # Cach nay khong bao gio bi Windows Firewall chan!
    tunnel_cmd = [
        "ssh", "-N", "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-R", f"{PORT}:127.0.0.1:{PORT}",
        f"{OPI6_USER}@{OPI6_IP}",
    ]
    print(f"[PC Stream] Dang mo SSH Reverse Tunnel sang {OPI6_USER}@{OPI6_IP}:{PORT} ...")
    tunnel_proc = subprocess.Popen(tunnel_cmd)

    url = f"http://127.0.0.1:{PORT}/{urllib.parse.quote(chosen)}"
    size_mb = os.path.getsize(os.path.join(VIDEO_DIR, chosen)) / (1024 * 1024)
    print("============================================================")
    print(f"PC Video Stream : {chosen} ({size_mb:.1f} MB)")
    print(f"OPI6 Local URL  : {url} (qua SSH Tunnel, khong bi Firewall chan)")
    print("Khong ton dung luong Orange Pi 6! Nhan Ctrl+C de dung.")
    print("============================================================")

    threading.Thread(target=notify_opi6, args=(url,), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), RangeVideoHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung PC Video Stream.")
    finally:
        tunnel_proc.terminate()


if __name__ == "__main__":
    main()
