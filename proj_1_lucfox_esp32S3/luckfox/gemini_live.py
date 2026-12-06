import base64
import json
import os
import socket
import ssl
import struct
import threading
import time


class SimpleWSSClient:
  """Minimal pure-stdlib RFC 6455 TLS WebSocket client."""

  def __init__(self, ssl_ctx_fn=None):
    self._ssl_ctx_fn = ssl_ctx_fn or ssl._create_unverified_context
    self._sock = None
    self._rx_buf = bytearray()
    self._send_lock = threading.Lock()
    self.closed = True

  @staticmethod
  def _mask_bytes(payload: bytes, mask: bytes) -> bytes:
    n = len(payload)
    if n == 0:
      return b""
    key_stream = (mask * ((n // 4) + 1))[:n]
    return (
        int.from_bytes(payload, "big") ^ int.from_bytes(key_stream, "big")
    ).to_bytes(n, "big")

  def connect(self, host: str, path: str, timeout_s: float = 12.0):
    self.close()
    raw_sock = socket.create_connection((host, 443), timeout=timeout_s)
    try:
      raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
      pass

    try:
      ctx = self._ssl_ctx_fn()
      sock = ctx.wrap_socket(raw_sock, server_hostname=host)
    except ssl.SSLCertVerificationError:
      raw_sock.close()
      raw_sock = socket.create_connection((host, 443), timeout=timeout_s)
      try:
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      except OSError:
        pass
      sock = ssl._create_unverified_context().wrap_socket(
          raw_sock, server_hostname=host
      )

    sock.settimeout(timeout_s)
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"\r\n"
    ).encode("ascii")
    sock.sendall(req)

    hdr_buf = bytearray()
    while b"\r\n\r\n" not in hdr_buf:
      chunk = sock.recv(4096)
      if not chunk:
        sock.close()
        raise ConnectionError("WebSocket handshake closed before headers")
      hdr_buf.extend(chunk)
      if len(hdr_buf) > 32768:
        sock.close()
        raise ConnectionError("WebSocket handshake headers too large")

    end_idx = hdr_buf.find(b"\r\n\r\n") + 4
    header_text = hdr_buf[:end_idx].decode("iso-8859-1", errors="replace")
    self._rx_buf = bytearray(hdr_buf[end_idx:])

    status_line = header_text.split("\r\n", 1)[0]
    if " 101 " not in status_line:
      sock.close()
      raise ConnectionError(f"WebSocket upgrade failed: {status_line}")

    self._sock = sock
    self.closed = False

  def _recv_exact(self, n: int) -> bytes:
    if n == 0:
      return b""
    while len(self._rx_buf) < n:
      chunk = self._sock.recv(max(4096, n - len(self._rx_buf)))
      if not chunk:
        raise ConnectionError("WebSocket EOF")
      self._rx_buf.extend(chunk)
    out = bytes(self._rx_buf[:n])
    del self._rx_buf[:n]
    return out

  def _send_frame(self, opcode: int, payload: bytes):
    if self.closed or self._sock is None:
      raise ConnectionError("WebSocket is closed")
    mask = os.urandom(4)
    n = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if n < 126:
      header.append(0x80 | n)
    elif n < 65536:
      header.append(0x80 | 126)
      header.extend(struct.pack("!H", n))
    else:
      header.append(0x80 | 127)
      header.extend(struct.pack("!Q", n))
    header.extend(mask)
    frame = bytes(header) + self._mask_bytes(payload, mask)
    with self._send_lock:
      self._sock.sendall(frame)

  def send_json(self, obj: dict):
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    self._send_frame(0x01, data)

  def send_ping(self, payload: bytes = b"ping"):
    self._send_frame(0x09, payload)

  def send_pong(self, payload: bytes = b""):
    self._send_frame(0x0A, payload)

  def _read_frame(self) -> tuple[bool, int, bytes]:
    b1, b2 = self._recv_exact(2)
    fin = (b1 & 0x80) != 0
    opcode = b1 & 0x0F
    masked = (b2 & 0x80) != 0
    length = b2 & 0x7F
    if length == 126:
      (length,) = struct.unpack("!H", self._recv_exact(2))
    elif length == 127:
      (length,) = struct.unpack("!Q", self._recv_exact(8))
    mask = self._recv_exact(4) if masked else b""
    payload = self._recv_exact(length)
    if masked:
      payload = self._mask_bytes(payload, mask)
    return fin, opcode, payload

  def recv_json(self, timeout_s: float = 15.0) -> dict | None:
    if self.closed or self._sock is None:
      raise ConnectionError("WebSocket is closed")
    self._sock.settimeout(timeout_s)
    msg_buf = bytearray()
    msg_opcode = None

    while True:
      fin, opcode, payload = self._read_frame()
      if opcode == 0x09:  # PING
        self.send_pong(payload)
        continue
      if opcode == 0x0A:  # PONG
        continue
      if opcode == 0x08:  # CLOSE
        code = 1000
        reason = ""
        if len(payload) >= 2:
          (code,) = struct.unpack("!H", payload[:2])
          reason = payload[2:].decode("utf-8", errors="ignore")
        self.close()
        raise RuntimeError(f"WS closed {code}: {reason}")

      if opcode in (0x01, 0x02):
        msg_opcode = opcode
        msg_buf = bytearray(payload)
      elif opcode == 0x00:
        msg_buf.extend(payload)
      else:
        continue

      if fin:
        if msg_opcode in (0x01, 0x02):
          text = msg_buf.decode("utf-8", errors="replace").strip()
          if not text:
            return None
          return json.loads(text)
        msg_buf.clear()
        msg_opcode = None

  def close(self):
    self.closed = True
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None
    self._rx_buf.clear()


class GeminiLiveClient:
  """Persistent Gemini Multimodal Live API session over WebSocket."""

  HOST = "generativelanguage.googleapis.com"
  DEFAULT_MODELS = [
      "gemini-2.5-flash-native-audio-preview-12-2025",
      "gemini-2.5-flash-native-audio-preview-09-2025",
      "gemini-2.0-flash-live-001",
  ]

  def __init__(self, ssl_ctx_fn=None, preferred_model: str = ""):
    self._ssl_ctx_fn = ssl_ctx_fn or ssl._create_unverified_context
    self._preferred_model = (preferred_model or "").strip()
    self._ws: SimpleWSSClient | None = None
    self._connected_at: float = 0.0
    self._api_key: str = ""
    self._voice: str = ""
    self._model: str = ""
    self._lock = threading.Lock()

  def _candidate_models(self) -> list[str]:
    out = []
    for m in [self._preferred_model] + self.DEFAULT_MODELS:
      if m and m not in out:
        out.append(m)
    return out

  def is_connected(self) -> bool:
    return (
        self._ws is not None
        and not self._ws.closed
        and (time.monotonic() - self._connected_at) < 240.0
    )

  def close(self):
    if self._ws is not None:
      self._ws.close()
      self._ws = None
    self._connected_at = 0.0

  def ensure_connected(
      self,
      api_key: str,
      voice: str,
      system_prompt: str,
      timeout_s: float = 12.0,
  ) -> str:
    api_key = (api_key or "").strip()
    if not api_key:
      raise RuntimeError("Chua nhap Gemini API Key.")

    with self._lock:
      if (
          self.is_connected()
          and self._api_key == api_key
          and self._voice == voice
      ):
        try:
          self._ws.send_ping()
          return self._model
        except Exception:
          self.close()

      self.close()
      path = (
          "/ws/google.ai.generativelanguage.v1beta."
          f"GenerativeService.BidiGenerateContent?key={api_key}"
      )
      last_err = None
      for model_name in self._candidate_models():
        ws = SimpleWSSClient(ssl_ctx_fn=self._ssl_ctx_fn)
        try:
          ws.connect(self.HOST, path, timeout_s=timeout_s)
          setup_msg = {
              "setup": {
                  "model": f"models/{model_name}",
                  "generationConfig": {
                      "responseModalities": ["AUDIO"],
                      "speechConfig": {
                          "voiceConfig": {
                              "prebuiltVoiceConfig": {
                                  "voiceName": voice or "Kore"
                              }
                          }
                      },
                  },
                  "outputAudioTranscription": {},
                  "inputAudioTranscription": {},
                  "systemInstruction": {"parts": [{"text": system_prompt}]},
              }
          }
          ws.send_json(setup_msg)

          deadline = time.monotonic() + min(timeout_s, 10.0)
          while time.monotonic() < deadline:
            ev = ws.recv_json(timeout_s=max(1.0, deadline - time.monotonic()))
            if ev and "setupComplete" in ev:
              self._ws = ws
              self._connected_at = time.monotonic()
              self._api_key = api_key
              self._voice = voice
              self._model = model_name
              print(f"[Live] Connected WSS ({model_name})", flush=True)
              return model_name
          raise TimeoutError("Live API setupComplete timeout")
        except Exception as e:
          ws.close()
          last_err = e
          print(f"[Live] Model {model_name} failed: {e}", flush=True)
      raise RuntimeError(f"Live API connect failed: {last_err}")

  def send_image(self, jpg_bytes: bytes):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    self._ws.send_json({
        "realtimeInput": {
            "mediaChunks": [{
                "mimeType": "image/jpeg",
                "data": base64.b64encode(jpg_bytes).decode("ascii"),
            }]
        }
    })

  def send_audio_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    self._ws.send_json({
        "realtimeInput": {
            "mediaChunks": [{
                "mimeType": f"audio/pcm;rate={sample_rate}",
                "data": base64.b64encode(pcm_bytes).decode("ascii"),
            }]
        }
    })

  def send_audio_end(self):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    self._ws.send_json({"realtimeInput": {"audioStreamEnd": True}})

  def send_context_hint(self, text: str):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    self._ws.send_json({
        "clientContent": {
            "turns": [{"role": "user", "parts": [{"text": text}]}],
            "turnComplete": False,
        }
    })

  def send_text_turn(self, prompt: str, jpg_bytes: bytes | None = None):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    parts = []
    if jpg_bytes:
      parts.append({
          "inlineData": {
              "mimeType": "image/jpeg",
              "data": base64.b64encode(jpg_bytes).decode("ascii"),
          }
      })
    parts.append({"text": prompt})
    self._ws.send_json({
        "clientContent": {
            "turns": [{"role": "user", "parts": parts}],
            "turnComplete": True,
        }
    })

  def iter_turn_events(self, timeout_s: float = 15.0):
    if not self._ws or self._ws.closed:
      raise ConnectionError("Live WS not connected")
    while True:
      ev = self._ws.recv_json(timeout_s=timeout_s)
      if not ev:
        continue
      yield ev
      sc = ev.get("serverContent")
      if isinstance(sc, dict) and sc.get("turnComplete"):
        break
