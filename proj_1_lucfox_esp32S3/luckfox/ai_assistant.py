import array
import base64
from collections import deque
import hashlib
import json
import math
import os
import queue
import re
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

from gemini_live import GeminiLiveClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
VOICE_CACHE_DIR = os.path.join(BASE_DIR, "voice_cache")
CONFIG_PATH = os.environ.get(
    "AI_CONFIG_PATH", os.path.join(BASE_DIR, "ai_config.json")
)
MIC_WAV_PATH = "/dev/shm/ai_mic.wav"
REPLY_WAV_PATH = "/dev/shm/ai_reply.wav"
BEEP_WAV_PATH = "/dev/shm/ai_beep.wav"

SYSTEM_PROMPT = (
    "Ban la tro ly AI hoi dap nhanh bang tieng Viet tren board Luckfox Pico Zero. "
    "Hay tra loi thang vao cau hoi cua nguoi dung that ngan gon, ro rang, tu nhien "
    "(1 den 2 cau ngan, khong dung markdown hay ky hieu la) de doc truc tiep ra loa."
)

_SENTENCE_SPLIT_RE = re.compile(r"(.+?[.!?。！？\n]+)\s*(.*)", re.S)


def _detect_fast_tts_backend() -> str:
  has_aplay = bool(shutil.which("aplay"))
  if shutil.which("ffmpeg") and has_aplay:
    return "ffmpeg"
  if shutil.which("mpg123"):
    return "mpg123"
  if shutil.which("madplay"):
    return "madplay"
  if shutil.which("sox") and has_aplay:
    return "sox"
  if shutil.which("gst-launch-1.0"):
    return "gst-launch-1.0"
  if shutil.which("espeak-ng") and has_aplay:
    return "espeak-ng"
  if shutil.which("espeak") and has_aplay:
    return "espeak"
  return "gemini_tts"


def _chunk_tts_text(text: str, max_len: int = 180) -> list[str]:
  text = " ".join((text or "").split())
  if not text:
    return []
  if len(text) <= max_len:
    return [text]
  chunks = []
  cur = text
  while len(cur) > max_len:
    cut = cur.rfind(" ", 0, max_len)
    if cut <= 20:
      cut = max_len
    chunks.append(cur[:cut].strip())
    cur = cur[cut:].strip()
  if cur:
    chunks.append(cur)
  return chunks


def load_dotenv(path: str = ENV_PATH):
  if not os.path.exists(path):
    return
  try:
    with open(path, "r", encoding="utf-8") as f:
      for raw in f:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
          continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
          os.environ[k] = v
  except OSError:
    pass


def _ssl_context():
  if os.environ.get("AI_SSL_INSECURE", "").strip() in ("1", "true", "yes"):
    return ssl._create_unverified_context()
  for ca in (
      "/etc/ssl/certs/ca-certificates.crt",
      "/etc/ssl/cert.pem",
      "/etc/pki/tls/certs/ca-bundle.crt",
  ):
    if os.path.isfile(ca):
      try:
        return ssl.create_default_context(cafile=ca)
      except Exception:
        break
  # Luckfox Buildroot thuong khong cai san ca-certificates
  return ssl._create_unverified_context()


def _parse_pcm_rate(mime_type: str, default_rate: int = 24000) -> int:
  if not mime_type:
    return default_rate
  for part in mime_type.split(";"):
    part = part.strip().lower()
    if part.startswith("rate="):
      try:
        return int(part.split("=", 1)[1])
      except ValueError:
        pass
  return default_rate


def _write_pcm_as_wav(pcm_bytes: bytes, wav_path: str, sample_rate: int = 24000):
  with wave.open(wav_path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)  # 16-bit signed LE
    wf.setframerate(sample_rate)
    wf.writeframes(pcm_bytes)


def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
  data_len = len(pcm_bytes)
  header = struct.pack(
      "<4sI4s4sIHHIIHH4sI",
      b"RIFF",
      36 + data_len,
      b"WAVE",
      b"fmt ",
      16,
      1,  # PCM
      1,  # Mono
      sample_rate,
      sample_rate * 2,
      2,
      16,
      b"data",
      data_len,
  )
  return header + pcm_bytes


def _pcm_rms(pcm_chunk: bytes) -> float:
  if len(pcm_chunk) < 2:
    return 0.0
  samples = array.array("h")
  samples.frombytes(pcm_chunk[: len(pcm_chunk) - (len(pcm_chunk) % 2)])
  if not samples:
    return 0.0
  acc = 0.0
  for s in samples:
    acc += s * s
  return math.sqrt(acc / len(samples))


def _normalize_pcm16(pcm_bytes: bytes) -> tuple[bytes, int, int]:
  n = len(pcm_bytes) - (len(pcm_bytes) % 2)
  if n < 2:
    return pcm_bytes, 0, 0
  samples = array.array("h")
  samples.frombytes(pcm_bytes[:n])
  if not samples:
    return pcm_bytes, 0, 0
  peak = max(abs(x) for x in samples)
  rms = int(_pcm_rms(pcm_bytes[:n]))
  if 150 < peak < 12000:
    gain = min(6.0, 14000.0 / peak)
    boosted = array.array(
        "h",
        (max(-32767, min(32767, int(x * gain))) for x in samples),
    )
    return boosted.tobytes(), peak, rms
  return pcm_bytes[:n], peak, rms


def _write_beep_wav(
    wav_path: str,
    freq: float = 880.0,
    duration_s: float = 0.16,
    sample_rate: int = 16000,
    volume: float = 0.35,
):
  n = int(sample_rate * duration_s)
  frames = bytearray()
  for i in range(n):
    env = 1.0
    if i < 200:
      env = i / 200.0
    elif i > n - 300:
      env = max(0.0, (n - i) / 300.0)
    val = int(
        32767 * volume * env * math.sin(2.0 * math.pi * freq * i / sample_rate)
    )
    frames.extend(struct.pack("<h", val))
  _write_pcm_as_wav(bytes(frames), wav_path, sample_rate=sample_rate)


def _strip_wav_header(raw: bytes) -> bytes:
  if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
    idx = raw.find(b"data")
    if idx != -1 and idx + 8 <= len(raw):
      return raw[idx + 8 :]
    return raw[44:]
  return raw


def _is_retryable_gemini_error(err: Exception) -> bool:
  if isinstance(err, (TimeoutError, socket.timeout)):
    return True
  msg = str(err).lower()
  return any(
      k in msg
      for k in (
          "gemini http 503",
          "gemini http 429",
          "unavailable",
          "timed out",
          "timeout",
          "reset by peer",
          "broken pipe",
      )
  )


def _is_timeout_error(err: Exception) -> bool:
  if isinstance(err, (TimeoutError, socket.timeout)):
    return True
  msg = str(err).lower()
  return "timed out" in msg or "timeout" in msg


class AIAssistant:
  def __init__(self, state):
    self.state = state
    self.lock = threading.Lock()
    self.busy = False
    self.stage = "idle"  # idle | listening | thinking | speaking | error
    self.stage_text = "San sang"
    self.last_prompt = ""
    self.last_answer = ""
    self.last_error = ""
    self.last_time = ""
    self.last_metrics = ""
    load_dotenv()
    self._last_greeted: dict[str, float] = {}
    self._greeted_session: set[str] = set()
    self._last_seen_any_t: float = 0.0
    self._last_seen_by_key: dict[str, float] = {}
    self._absent_reset_s: float = float(
        os.environ.get("GREET_ABSENT_RESET_S", "2.5") or "2.5"
    )
    self._streak_key: str = ""
    self._streak_count: int = 0
    self._cache_lock = threading.Lock()
    self._verified_name: str = ""
    self._verified_at: float = 0.0
    self._verify_ttl_s: float = float(
        os.environ.get("FACE_VERIFY_TTL_S", "8.0") or "8.0"
    )
    self._history: list[dict] = []
    self._chat_log: deque[dict] = deque(maxlen=40)
    self._chat_seq: int = 0
    self.tts_backend = _detect_fast_tts_backend()
    print(f"[AI] TTS backend: {self.tts_backend}", flush=True)
    self.config = {
        "api_key": os.environ.get("GEMINI_API_KEY", "").strip(),
        "vision_model": os.environ.get(
            "AI_QA_MODEL", "gemini-2.5-flash-lite"
        ).strip(),
        "tts_model": os.environ.get(
            "AI_TTS_MODEL", "gemini-2.5-flash-preview-tts"
        ).strip(),
        "voice": os.environ.get("AI_VOICE", "Kore").strip(),
        "record_sec": int(os.environ.get("AI_RECORD_SEC", "4") or "4"),
        "rec_dev": os.environ.get("ALSA_REC_DEV", "default").strip(),
        "play_dev": os.environ.get("ALSA_PLAY_DEV", "default").strip(),
        "auto_greet": os.environ.get("AUTO_GREET", "1").strip()
        not in ("0", "false", "False"),
        "greet_cooldown_s": float(
            os.environ.get("GREET_COOLDOWN_S", "20") or "20"
        ),
        "face_lock": os.environ.get("AI_FACE_LOCK", "1").strip()
        not in ("0", "false", "False"),
        "send_image": False,
        "use_live": os.environ.get("AI_USE_LIVE", "0").strip()
        in ("1", "true", "yes"),
        "live_model": os.environ.get(
            "AI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"
        ).strip(),
    }
    self._load_config()
    self.live = GeminiLiveClient(
        ssl_ctx_fn=_ssl_context, preferred_model=self.config["live_model"]
    )
    self.prewarm_all_async()
    self.prewarm_live_async()

  def _load_config(self):
    if not os.path.exists(CONFIG_PATH):
      return
    try:
      with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
      if isinstance(data, dict):
        for k in self.config:
          if k in ("vision_model", "tts_model", "live_model"):
            continue
          if k in data and data[k] not in (None, ""):
            self.config[k] = data[k]
    except Exception as e:
      print(f"[AI] Khong doc duoc {CONFIG_PATH}: {e}", flush=True)

  def _save_config(self):
    try:
      tmp = CONFIG_PATH + ".tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        json.dump(self.config, f, ensure_ascii=False, indent=2)
      os.replace(tmp, CONFIG_PATH)
    except Exception as e:
      print(f"[AI] Loi luu {CONFIG_PATH}: {e}", flush=True)

  def update_config(self, updates: dict) -> dict:
    with self.lock:
      if "api_key" in updates:
        k = str(updates["api_key"]).strip()
        if k:
          self.config["api_key"] = k
      if "voice" in updates and str(updates["voice"]).strip():
        self.config["voice"] = str(updates["voice"]).strip()
      if "rec_dev" in updates and str(updates["rec_dev"]).strip():
        self.config["rec_dev"] = str(updates["rec_dev"]).strip()
      if "play_dev" in updates and str(updates["play_dev"]).strip():
        self.config["play_dev"] = str(updates["play_dev"]).strip()
      if "record_sec" in updates:
        try:
          sec = int(updates["record_sec"])
          self.config["record_sec"] = max(2, min(10, sec))
        except (TypeError, ValueError):
          pass
      if "auto_greet" in updates:
        self.config["auto_greet"] = bool(updates["auto_greet"])
      if "greet_cooldown_s" in updates:
        try:
          cd = float(updates["greet_cooldown_s"])
          self.config["greet_cooldown_s"] = max(5.0, min(300.0, cd))
        except (TypeError, ValueError):
          pass
      if "use_live" in updates:
        self.config["use_live"] = bool(updates["use_live"])
      if "face_lock" in updates:
        self.config["face_lock"] = bool(updates["face_lock"])
      if "send_image" in updates:
        self.config["send_image"] = bool(updates["send_image"])
      self._save_config()
    if updates.get("api_key") or updates.get("voice"):
      self.live.close()
      self.prewarm_live_async()
    if updates.get("api_key"):
      self.prewarm_all_async()
    return self.get_status()

  def get_verified_user(self) -> tuple[str, float]:
    with self.lock:
      if not self._verified_name:
        return "", 0.0
      rem = self._verify_ttl_s - (time.monotonic() - self._verified_at)
      if rem <= 0:
        return "", 0.0
      return self._verified_name, round(rem, 1)

  def clear_history(self):
    with self.lock:
      self._history.clear()
      self._chat_log.clear()

  def _append_log(
      self,
      role: str,
      speaker: str,
      text: str,
      meta: str = "",
      has_mic: bool = False,
  ) -> int:
    with self.lock:
      self._chat_seq += 1
      eid = self._chat_seq
      self._chat_log.append({
          "id": eid,
          "time": time.strftime("%H:%M:%S"),
          "role": role,
          "speaker": speaker,
          "text": text,
          "meta": meta,
          "has_mic": has_mic,
      })
      return eid

  def _update_log(
      self,
      entry_id: int,
      text: str | None = None,
      meta: str | None = None,
      speaker: str | None = None,
  ):
    with self.lock:
      for item in reversed(self._chat_log):
        if item["id"] == entry_id:
          if text is not None:
            item["text"] = text
          if meta is not None:
            item["meta"] = meta
          if speaker is not None:
            item["speaker"] = speaker
          break

  def get_status(self) -> dict:
    verified_name, verified_ttl = self.get_verified_user()
    with self.lock:
      key = self.config.get("api_key", "")
      masked = (
          (key[:6] + "..." + key[-4:])
          if len(key) >= 12
          else ("***" if key else "")
      )
      return {
          "busy": self.busy,
          "stage": self.stage,
          "stage_text": self.stage_text,
          "last_prompt": self.last_prompt,
          "last_answer": self.last_answer,
          "last_error": self.last_error,
          "last_time": self.last_time,
          "last_metrics": self.last_metrics,
          "has_key": bool(key),
          "api_key_masked": masked,
          "voice": self.config["voice"],
          "record_sec": self.config["record_sec"],
          "rec_dev": self.config["rec_dev"],
          "play_dev": self.config["play_dev"],
          "auto_greet": bool(self.config.get("auto_greet", True)),
          "greet_cooldown_s": float(self.config.get("greet_cooldown_s", 20.0)),
          "face_lock": bool(self.config.get("face_lock", True)),
          "send_image": bool(self.config.get("send_image", False)),
          "verified_user": verified_name,
          "verified_ttl": verified_ttl,
          "tts_backend": self.tts_backend,
          "history_len": len(self._history) // 2,
          "chat_log": list(self._chat_log),
          "has_mic_wav": os.path.isfile(MIC_WAV_PATH),
          "use_live": bool(self.config.get("use_live", False)),
          "live_connected": self.live.is_connected(),
          "has_arecord": bool(shutil.which("arecord")),
          "has_aplay": bool(shutil.which("aplay")),
      }

  def _set_stage(self, stage: str, text: str, err: str = ""):
    with self.lock:
      self.stage = stage
      self.stage_text = text
      if err:
        self.last_error = err

  def _get_latest_frame_and_npu(self) -> tuple[bytes | None, str]:
    jpg = None
    npu_summary = ""
    with self.state.ui_lock:
      jpg = self.state.ui_jpeg
      faces = list(self.state.ui_status.get("faces") or [])
    if not jpg:
      with self.state.cond:
        jpg = self.state.latest_jpg
    if faces:
      names = []
      strangers = 0
      for f in faces:
        if f.get("known") is True:
          names.append(str(f.get("name", "nguoi quen")))
        elif f.get("known") is False:
          strangers += 1
      parts = []
      if names:
        parts.append("nguoi quen: " + ", ".join(names))
      if strangers:
        parts.append(f"{strangers} nguoi la")
      if parts:
        npu_summary = (
            "Thong tin tu NPU nhan dien khuon mat: " + "; ".join(parts) + "."
        )
    return jpg, npu_summary

  def _play_wav(self, wav_path: str):
    aplay = shutil.which("aplay")
    if not aplay:
      raise RuntimeError("Khong tim thay lenh aplay tren Luckfox.")
    dev = self.config.get("play_dev", "default")
    cmd = [aplay, "-q"]
    if dev and dev != "default":
      cmd += ["-D", dev]
    cmd.append(wav_path)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
      p2 = subprocess.run(
          [aplay, "-q", "-D", "plughw:0,0", wav_path],
          capture_output=True,
          text=True,
          timeout=30,
      )
      if p2.returncode != 0:
        raise RuntimeError(f"aplay loi: {(p.stderr or p2.stderr).strip()}")

  def _open_raw_aplay(self, sample_rate: int = 24000) -> subprocess.Popen:
    aplay = shutil.which("aplay")
    if not aplay:
      raise RuntimeError("Khong tim thay lenh aplay tren Luckfox.")
    dev = self.config.get("play_dev", "default")
    candidates = [dev] if dev and dev != "default" else ["default", "plughw:0,0"]
    last_err = ""
    for d in candidates:
      cmd = [
          aplay,
          "-q",
          "-t",
          "raw",
          "-f",
          "S16_LE",
          "-r",
          str(sample_rate),
          "-c",
          "1",
      ]
      if d and d != "default":
        cmd += ["-D", d]
      proc = subprocess.Popen(
          cmd,
          stdin=subprocess.PIPE,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.PIPE,
      )
      time.sleep(0.05)
      if proc.poll() is None:
        return proc
      last_err = proc.stderr.read().decode("utf-8", errors="ignore").strip()
    raise RuntimeError(f"Khong mo duoc aplay raw stream: {last_err}")

  def _record_wav_fixed(self, wav_path: str, seconds: int):
    arecord = shutil.which("arecord")
    if not arecord:
      raise RuntimeError("Khong tim thay lenh arecord tren Luckfox.")
    dev = self.config.get("rec_dev", "default")
    cmd = [
        arecord,
        "-q",
        "-f",
        "S16_LE",
        "-r",
        "16000",
        "-c",
        "1",
        "-d",
        str(seconds),
    ]
    if dev and dev != "default":
      cmd += ["-D", dev]
    cmd.append(wav_path)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 8)
    if p.returncode != 0:
      cmd2 = [
          arecord,
          "-q",
          "-D",
          "plughw:0,0",
          "-f",
          "S16_LE",
          "-r",
          "16000",
          "-c",
          "1",
          "-d",
          str(seconds),
          wav_path,
      ]
      p2 = subprocess.run(
          cmd2, capture_output=True, text=True, timeout=seconds + 8
      )
      if p2.returncode != 0:
        raise RuntimeError(f"arecord loi: {(p.stderr or p2.stderr).strip()}")

  def _record_wav_vad(
      self, max_seconds: int
  ) -> tuple[bytes, float, int, int]:
    """Thu am 16kHz tu mic, chong cat giua cau va tu tang gain neu mic nho."""
    arecord = shutil.which("arecord")
    if not arecord:
      raise RuntimeError("Khong tim thay lenh arecord tren Luckfox.")
    dev = self.config.get("rec_dev", "default")
    sample_rate = 16000
    chunk_ms = 100
    chunk_bytes = int(sample_rate * 2 * chunk_ms / 1000)  # 3200 bytes = 100ms
    max_chunks = max(18, int(max_seconds * 1000 / chunk_ms))

    cmd = [
        arecord,
        "-q",
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-r",
        str(sample_rate),
        "-c",
        "1",
        "-d",
        str(max_seconds),
    ]
    if dev and dev != "default":
      cmd += ["-D", dev]

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    pcm = bytearray()
    ambient_samples = []
    speech_started = False
    speech_chunks = 0
    silent_after_speech = 0

    try:
      for i in range(max_chunks):
        chunk = proc.stdout.read(chunk_bytes)
        if not chunk:
          break
        pcm.extend(chunk)
        rms = _pcm_rms(chunk)
        # 300ms dau do tieng on nen (quat/may lanh)
        if i < 3:
          ambient_samples.append(rms)
          continue
        noise_floor = (
            sum(ambient_samples) / len(ambient_samples)
            if ambient_samples
            else 250.0
        )
        start_thr = max(noise_floor * 1.9, 380.0)
        stop_thr = max(noise_floor * 1.35, 250.0)

        if not speech_started:
          if rms >= start_thr:
            speech_started = True
            speech_chunks = 1
            silent_after_speech = 0
        else:
          if rms >= stop_thr:
            speech_chunks += 1
            silent_after_speech = 0
          else:
            silent_after_speech += 1
            # Da noi >= 0.4s va im lang >= 0.9s (tong >= 1.8s) -> dung som
            if speech_chunks >= 4 and silent_after_speech >= 9 and i >= 18:
              break
    finally:
      if proc.poll() is None:
        proc.terminate()
        try:
          proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
          proc.kill()

    dur = time.perf_counter() - t0
    if len(pcm) < chunk_bytes * 3:
      # Fallback neu raw pipe that bai
      self._record_wav_fixed(MIC_WAV_PATH, max_seconds)
      with open(MIC_WAV_PATH, "rb") as f:
        raw_wav = f.read()
      norm_pcm, peak, rms = _normalize_pcm16(_strip_wav_header(raw_wav))
      wav_bytes = _pcm_to_wav_bytes(norm_pcm, sample_rate=sample_rate)
      try:
        with open(MIC_WAV_PATH, "wb") as f:
          f.write(wav_bytes)
      except OSError:
        pass
      return wav_bytes, time.perf_counter() - t0, peak, rms

    norm_pcm, peak, rms = _normalize_pcm16(bytes(pcm))
    wav_bytes = _pcm_to_wav_bytes(norm_pcm, sample_rate=sample_rate)
    try:
      with open(MIC_WAV_PATH, "wb") as f:
        f.write(wav_bytes)
    except OSError:
      pass
    return wav_bytes, dur, peak, rms

  def _urlopen_with_ssl_fallback(
      self, req: urllib.request.Request, timeout_s: int
  ):
    try:
      return urllib.request.urlopen(
          req, timeout=timeout_s, context=_ssl_context()
      )
    except urllib.error.HTTPError as e:
      err_txt = ""
      try:
        err_txt = e.read().decode("utf-8", errors="ignore")[:300]
      except Exception:
        pass
      raise RuntimeError(f"Gemini HTTP {e.code}: {err_txt}")
    except urllib.error.URLError as e:
      if isinstance(e.reason, ssl.SSLCertVerificationError):
        try:
          return urllib.request.urlopen(
              req, timeout=timeout_s, context=ssl._create_unverified_context()
          )
        except urllib.error.HTTPError as he:
          err_txt = he.read().decode("utf-8", errors="ignore")[:300]
          raise RuntimeError(f"Gemini HTTP {he.code}: {err_txt}")
      raise RuntimeError(f"Loi ket noi Gemini: {e}")

  def _gemini_post(self, model: str, payload: dict, timeout_s: int = 45) -> dict:
    api_key = self.config.get("api_key", "").strip()
    if not api_key:
      raise RuntimeError("Chua nhap Gemini API Key.")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with self._urlopen_with_ssl_fallback(req, timeout_s=timeout_s) as resp:
      return json.loads(resp.read().decode("utf-8"))

  def _gemini_stream_sse(
      self, model: str, payload: dict, timeout_s: int = 45
  ):
    """Generator doc tung su kien JSON tu :streamGenerateContent?alt=sse."""
    api_key = self.config.get("api_key", "").strip()
    if not api_key:
      raise RuntimeError("Chua nhap Gemini API Key.")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:streamGenerateContent?alt=sse&key={api_key}"
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    with self._urlopen_with_ssl_fallback(req, timeout_s=timeout_s) as resp:
      while True:
        raw_line = resp.readline()
        if not raw_line:
          break
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data:"):
          continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
          continue
        try:
          yield json.loads(data_str)
        except json.JSONDecodeError:
          continue

  def _tts_payload(self, text: str) -> dict:
    tts_prompt = (
        "Read the following Vietnamese text aloud verbatim in a natural "
        "voice. Do not reply, explain, or add any extra words:\n"
        f"{text}"
    )
    return {
        "contents": [{"parts": [{"text": tts_prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": self.config.get("voice", "Kore")
                    }
                }
            },
        },
    }

  def _fetch_gtts_mp3(self, text: str) -> bytes:
    q = urllib.parse.quote(text)
    url = (
        "https://translate.google.com/translate_tts"
        f"?ie=UTF-8&client=tw-ob&tl=vi&q={q}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux armv7l) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        },
    )
    with self._urlopen_with_ssl_fallback(req, timeout_s=10) as resp:
      return resp.read()

  def _gtts_to_wav(self, text: str, out_wav: str):
    chunks = _chunk_tts_text(text, max_len=180)
    if not chunks:
      raise RuntimeError("TTS text rong")
    mp3_all = bytearray()
    for ch in chunks:
      mp3_all.extend(self._fetch_gtts_mp3(ch))
    mp3_bytes = bytes(mp3_all)
    if len(mp3_bytes) < 64:
      raise RuntimeError("Google Translate TTS tra ve rong")

    in_mp3 = "/dev/shm/gtts_in.mp3"
    if self.tts_backend == "ffmpeg":
      p = subprocess.run(
          [
              "ffmpeg",
              "-y",
              "-loglevel",
              "error",
              "-f",
              "mp3",
              "-i",
              "pipe:0",
              "-f",
              "wav",
              "-ar",
              "24000",
              "-ac",
              "1",
              out_wav,
          ],
          input=mp3_bytes,
          capture_output=True,
          timeout=15,
      )
      if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", errors="ignore"))
      return

    with open(in_mp3, "wb") as f:
      f.write(mp3_bytes)
    if self.tts_backend == "mpg123":
      cmd = ["mpg123", "-q", "-w", out_wav, in_mp3]
    elif self.tts_backend == "madplay":
      cmd = ["madplay", "-Q", "-o", f"wave:{out_wav}", in_mp3]
    elif self.tts_backend == "sox":
      cmd = ["sox", "-t", "mp3", in_mp3, "-r", "24000", "-c", "1", out_wav]
    else:
      raise RuntimeError(f"Unsupported wav converter: {self.tts_backend}")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
      raise RuntimeError(p.stderr.strip())

  def _speak_text_fast(self, text: str, aplay_state: dict, t_start: float):
    backend = self.tts_backend
    if backend == "gemini_tts":
      self._stream_tts_sentence_to_aplay(text, aplay_state, t_start)
      return

    try:
      chunks = _chunk_tts_text(text, max_len=180)
      if backend in ("espeak-ng", "espeak"):
        for ch in chunks:
          if aplay_state["first_audio_s"] is None:
            aplay_state["first_audio_s"] = time.perf_counter() - t_start
            self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
          p_es = subprocess.run(
              [backend, "-v", "vi", "--stdout", ch],
              capture_output=True,
              timeout=10,
              check=True,
          )
          raw = _strip_wav_header(p_es.stdout)
          if aplay_state["proc"] is None:
            aplay_state["proc"] = self._open_raw_aplay(sample_rate=22050)
          aplay_state["proc"].stdin.write(raw)
          aplay_state["proc"].stdin.flush()
        return

      for ch in chunks:
        mp3_bytes = self._fetch_gtts_mp3(ch)
        if not mp3_bytes:
          continue
        if backend == "ffmpeg":
          p_ff = subprocess.run(
              [
                  "ffmpeg",
                  "-loglevel",
                  "error",
                  "-f",
                  "mp3",
                  "-i",
                  "pipe:0",
                  "-f",
                  "s16le",
                  "-ar",
                  "24000",
                  "-ac",
                  "1",
                  "pipe:1",
              ],
              input=mp3_bytes,
              capture_output=True,
              timeout=15,
              check=True,
          )
          if p_ff.stdout:
            if aplay_state["proc"] is None:
              aplay_state["proc"] = self._open_raw_aplay(sample_rate=24000)
            if aplay_state["first_audio_s"] is None:
              aplay_state["first_audio_s"] = time.perf_counter() - t_start
              self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
            aplay_state["proc"].stdin.write(p_ff.stdout)
            aplay_state["proc"].stdin.flush()
        elif backend == "mpg123":
          if aplay_state["first_audio_s"] is None:
            aplay_state["first_audio_s"] = time.perf_counter() - t_start
            self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
          subprocess.run(
              ["mpg123", "-q", "-"], input=mp3_bytes, timeout=20, check=True
          )
        elif backend == "madplay":
          if aplay_state["first_audio_s"] is None:
            aplay_state["first_audio_s"] = time.perf_counter() - t_start
            self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
          subprocess.run(
              ["madplay", "-Q", "-"], input=mp3_bytes, timeout=20, check=True
          )
        elif backend == "sox":
          tmp_mp3 = "/dev/shm/gtts_chunk.mp3"
          tmp_wav = "/dev/shm/gtts_chunk.wav"
          with open(tmp_mp3, "wb") as f:
            f.write(mp3_bytes)
          subprocess.run(
              ["sox", "-t", "mp3", tmp_mp3, "-r", "24000", "-c", "1", tmp_wav],
              capture_output=True,
              timeout=15,
              check=True,
          )
          if aplay_state["first_audio_s"] is None:
            aplay_state["first_audio_s"] = time.perf_counter() - t_start
            self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
          self._play_wav(tmp_wav)
        elif backend == "gst-launch-1.0":
          tmp_mp3 = "/dev/shm/gtts_chunk.mp3"
          with open(tmp_mp3, "wb") as f:
            f.write(mp3_bytes)
          if aplay_state["first_audio_s"] is None:
            aplay_state["first_audio_s"] = time.perf_counter() - t_start
            self._set_stage("speaking", "Dang tra loi qua loa 8 Ohm...")
          subprocess.run(
              ["gst-launch-1.0", "-q", "playbin", f"uri=file://{tmp_mp3}"],
              capture_output=True,
              timeout=20,
              check=True,
          )
    except Exception as e:
      print(f"[AI] Fast TTS fallback sang Gemini TTS ({e})", flush=True)
      self._stream_tts_sentence_to_aplay(text, aplay_state, t_start)

  def _stream_tts_sentence_to_aplay(
      self, text: str, aplay_state: dict, t_start: float
  ):
    """Stream tung chunk PCM 24kHz tu Gemini TTS thang vao aplay stdin."""
    payload = self._tts_payload(text)
    got_audio = False
    for attempt in range(2):
      try:
        for ev in self._gemini_stream_sse(
            self.config["tts_model"], payload, timeout_s=20
        ):
          cands = ev.get("candidates") or []
          if not cands:
            continue
          parts = (cands[0].get("content") or {}).get("parts") or []
          for p in parts:
            inline = p.get("inlineData") or p.get("inline_data")
            if not inline or not inline.get("data"):
              continue
            mime = (
                inline.get("mimeType")
                or inline.get("mime_type")
                or "audio/pcm;rate=24000"
            )
            raw = _strip_wav_header(base64.b64decode(inline["data"]))
            if not raw:
              continue
            if aplay_state["proc"] is None:
              rate = _parse_pcm_rate(mime, 24000)
              aplay_state["proc"] = self._open_raw_aplay(sample_rate=rate)
              if aplay_state["first_audio_s"] is None:
                aplay_state["first_audio_s"] = time.perf_counter() - t_start
                self._set_stage("speaking", "Dang phat truc tiep ra loa 8 Ohm...")
            aplay_state["proc"].stdin.write(raw)
            aplay_state["proc"].stdin.flush()
            got_audio = True
        break
      except Exception as e:
        if got_audio:
          raise
        if attempt == 0 and _is_retryable_gemini_error(e):
          print(f"[AI] TTS SSE ban (503/429), thu lai sau 1s: {e}", flush=True)
          time.sleep(1.0)
          continue
        print(f"[AI] TTS SSE fallback sang generateContent ({e})", flush=True)
        break

    if not got_audio:
      self._synthesize_tts_to_wav(text, REPLY_WAV_PATH)
      if aplay_state["first_audio_s"] is None:
        aplay_state["first_audio_s"] = time.perf_counter() - t_start
        self._set_stage("speaking", "Dang phat ra loa 8 Ohm...")
      if aplay_state["proc"] is not None:
        with open(REPLY_WAV_PATH, "rb") as f:
          raw = _strip_wav_header(f.read())
        aplay_state["proc"].stdin.write(raw)
        aplay_state["proc"].stdin.flush()
      else:
        self._play_wav(REPLY_WAV_PATH)

  def _synthesize_tts_to_wav(self, text: str, out_wav: str):
    if self.tts_backend in ("ffmpeg", "mpg123", "madplay", "sox"):
      try:
        self._gtts_to_wav(text, out_wav)
        return
      except Exception as e:
        print(f"[AI] Fast WAV fallback sang Gemini TTS ({e})", flush=True)

    payload = self._tts_payload(text)
    res = self._gemini_post(self.config["tts_model"], payload, timeout_s=15)
    cands = res.get("candidates") or []
    if not cands:
      raise RuntimeError("Gemini TTS khong tra ve am thanh.")
    parts = (cands[0].get("content") or {}).get("parts") or []
    inline = None
    for p in parts:
      if "inlineData" in p:
        inline = p["inlineData"]
        break
      if "inline_data" in p:
        inline = p["inline_data"]
        break
    if not inline or not inline.get("data"):
      raise RuntimeError("Phan hoi TTS khong co du lieu audio.")
    mime = (
        inline.get("mimeType")
        or inline.get("mime_type")
        or "audio/pcm;rate=24000"
    )
    raw = base64.b64decode(inline["data"])
    if "wav" in mime.lower():
      with open(out_wav, "wb") as f:
        f.write(raw)
    else:
      rate = _parse_pcm_rate(mime, 24000)
      _write_pcm_as_wav(raw, out_wav, sample_rate=rate)

  def _ask_and_speak_streaming(
      self,
      jpg_bytes: bytes | None,
      wav_bytes: bytes | None,
      text_prompt: str,
      npu_summary: str,
      speak: bool,
      prompt_label: str,
      mic_dur_s: float = 0.0,
      verified_name: str = "",
      mic_info: str = "",
  ):
    """Pipeline 2 tang song song: Q&A SSE -> chia cau -> Fast TTS -> loa 8 Ohm."""
    is_voice = bool(wav_bytes)
    user_label = f"Anh {verified_name}" if verified_name else "Bạn"
    parts = []
    if jpg_bytes:
      parts.append({
          "inline_data": {
              "mime_type": "image/jpeg",
              "data": base64.b64encode(jpg_bytes).decode("ascii"),
          }
      })
    if wav_bytes:
      parts.append({
          "inline_data": {
              "mime_type": "audio/wav",
              "data": base64.b64encode(wav_bytes).decode("ascii"),
          }
      })
      user_hint = (
          "Hay nghe that ky file am thanh tieng Viet. Tra ve DUNG dinh dang 2"
          " dong sau:\n"
          "NGHE: <chep lai chinh xac cau nguoi dung vua noi bang tieng Viet;"
          " neu chi co tap am hoac khong nghe ro thi ghi KHONG_RO>\n"
          "DAP: <tra loi thang vao cau hoi ngan gon 1-2 cau bang tieng Viet,"
          " khong markdown; neu NGHE la KHONG_RO thi nhac nguoi dung noi gan"
          " mic va ro hon>"
      )
    else:
      user_hint = text_prompt or "Xin chao!"

    if verified_name:
      user_hint = (
          f"{user_hint}\n(Nguoi dang hoi da xac thuc khuon mat la anh"
          f" {verified_name}.)"
      )
    if npu_summary and jpg_bytes:
      user_hint = f"{user_hint}\n({npu_summary})"
    parts.append({"text": user_hint})

    if is_voice:
      user_log_id = self._append_log(
          "user",
          user_label,
          "🎙️ (Đang nghe & chép lời...)",
          meta=mic_info,
          has_mic=True,
      )
    else:
      user_log_id = self._append_log("user", user_label, text_prompt)
    ai_log_id = self._append_log("ai", "AI", "...")

    primary_model = self.config["vision_model"]
    fb_env = os.environ.get("AI_FALLBACK_MODELS", "").strip()
    fb_list = (
        [m.strip() for m in fb_env.split(",") if m.strip()]
        if fb_env
        else ["gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.5-flash"]
    )
    models_to_try: list[str] = []
    for m in [primary_model] + fb_list:
      if m and m not in models_to_try:
        models_to_try.append(m)

    # Thu model chinh (retry nhanh neu 503/429, chuyen ngay sang fallback neu timeout)
    t_ai = time.perf_counter()
    first_tok_s = None
    sent_q: queue.Queue[str | None] = queue.Queue()
    aplay_state = {"proc": None, "first_audio_s": None}
    tts_err = []

    def tts_consumer():
      try:
        while True:
          sentence = sent_q.get()
          if sentence is None:
            break
          s = sentence.strip()
          if not s:
            continue
          self._speak_text_fast(s, aplay_state, t_ai)
      except Exception as e:
        tts_err.append(str(e))
      finally:
        proc = aplay_state["proc"]
        if proc is not None:
          try:
            proc.stdin.close()
          except Exception:
            pass
          try:
            proc.wait(timeout=30)
          except Exception:
            proc.kill()

    tts_thread = None
    if speak:
      tts_thread = threading.Thread(target=tts_consumer, daemon=True)
      tts_thread.start()

    with self.lock:
      self.last_prompt = prompt_label
      self.last_answer = ""
      self.last_time = time.strftime("%H:%M:%S")
      self.last_metrics = ""
      history_copy = list(self._history)

    full_text = ""
    pending_buf = ""
    raw_stream = ""
    heard_text = ""
    heard_updated = False
    dap_started = not is_voice
    used_model = primary_model

    def make_payload(model_name: str) -> dict:
      gen_cfg: dict = {
          "temperature": 0.4,
          "maxOutputTokens": 240 if is_voice else 180,
      }
      if "2.5" in model_name:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
      return {
          "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
          "contents": history_copy + [{"role": "user", "parts": parts}],
          "generationConfig": gen_cfg,
      }

    def _emit_answer_delta(delta: str):
      nonlocal full_text, pending_buf
      if not delta:
        return
      full_text += delta
      pending_buf += delta
      ans_clean = full_text.strip()
      with self.lock:
        self.last_answer = ans_clean
      self._update_log(ai_log_id, text=ans_clean or "...")

      if speak:
        while True:
          m = _SENTENCE_SPLIT_RE.match(pending_buf)
          if not m:
            break
          sent, rest = m.group(1).strip(), m.group(2)
          if len(sent) >= 6:
            sent_q.put(sent)
            pending_buf = rest
          else:
            break

    def _update_heard(raw_heard: str):
      nonlocal heard_text, heard_updated
      heard_text = " ".join(raw_heard.split()).strip()
      heard_updated = True
      if heard_text.upper() == "KHONG_RO":
        disp = "🎙️ (Không nghe rõ — hãy nói gần mic hơn)"
      else:
        disp = f"🎙️ {heard_text}"
      self._update_log(user_log_id, text=disp)
      with self.lock:
        self.last_prompt = disp

    def push_text_chunk(chunk: str):
      nonlocal first_tok_s, raw_stream, dap_started
      if not chunk:
        return
      if first_tok_s is None:
        first_tok_s = time.perf_counter() - t_ai

      if not is_voice:
        _emit_answer_delta(chunk)
        return

      raw_stream += chunk
      if not heard_updated:
        m_nghe = re.search(r"NGHE\s*:\s*(.+?)\r?\n", raw_stream, re.I)
        if m_nghe:
          _update_heard(m_nghe.group(1))

      if not dap_started:
        m_dap = re.search(r"DAP\s*:\s*", raw_stream, re.I)
        if m_dap:
          if not heard_updated:
            m_nghe2 = re.search(
                r"NGHE\s*:\s*(.+)", raw_stream[: m_dap.start()], re.I | re.S
            )
            if m_nghe2:
              _update_heard(m_nghe2.group(1))
          dap_started = True
          _emit_answer_delta(raw_stream[m_dap.end() :])
        elif len(raw_stream) >= 60 and "NGHE" not in raw_stream.upper():
          dap_started = True
          _emit_answer_delta(raw_stream)
      else:
        _emit_answer_delta(chunk)

    try:
      last_err: Exception | None = None
      for idx, model_name in enumerate(models_to_try):
        max_tries = 2 if idx == 0 else 1
        succeeded = False
        for attempt_no in range(1, max_tries + 1):
          if idx > 0 or attempt_no > 1:
            self._set_stage(
                "thinking",
                f"Model ban/cham, dang chuyen sang {model_name}...",
            )
          payload = make_payload(model_name)
          try:
            for ev in self._gemini_stream_sse(model_name, payload, timeout_s=12):
              cands = ev.get("candidates") or []
              if not cands:
                continue
              ev_parts = (cands[0].get("content") or {}).get("parts") or []
              chunk = "".join(
                  p.get("text", "") for p in ev_parts if p.get("text")
              )
              push_text_chunk(chunk)
            used_model = model_name
            last_err = None
            succeeded = True
            break
          except Exception as e:
            last_err = e
            if full_text:
              raise
            if not _is_retryable_gemini_error(e):
              raise
            print(
                f"[AI] {model_name} lan {attempt_no} loi tam thoi: {e}",
                flush=True,
            )
            # Neu timeout 15s thi chuyen ngay sang model du phong, khong doi lai model chinh
            if _is_timeout_error(e):
              break
            if attempt_no < max_tries:
              time.sleep(0.8)
        if succeeded:
          break

      # Fallback cuoi cung bang non-streaming :generateContent neu toan bo SSE deu timeout/503
      if last_err is not None and not full_text:
        fb_model = models_to_try[-1]
        self._set_stage(
            "thinking", f"Dang thu goi non-stream qua {fb_model}..."
        )
        res = self._gemini_post(fb_model, make_payload(fb_model), timeout_s=18)
        cands = res.get("candidates") or []
        out_parts = (
            (cands[0].get("content") or {}).get("parts") or []
            if cands
            else []
        )
        txt = "".join(p.get("text", "") for p in out_parts if p.get("text"))
        if txt:
          push_text_chunk(txt)
          used_model = fb_model
          last_err = None

      if last_err is not None:
        raise last_err

      if is_voice and not dap_started and raw_stream.strip():
        dap_started = True
        _emit_answer_delta(raw_stream.strip())
      if is_voice and not heard_updated:
        self._update_log(user_log_id, text="🎙️ (Không chép được lời)")

      if speak and pending_buf.strip():
        sent_q.put(pending_buf.strip())
    except Exception as e:
      if not full_text.strip():
        self._update_log(ai_log_id, text=f"⚠️ Lỗi: {e}")
      raise
    finally:
      if speak:
        sent_q.put(None)

    vision_s = time.perf_counter() - t_ai
    if tts_thread is not None:
      tts_thread.join()

    if not full_text.strip():
      raise RuntimeError("Gemini khong tra ve cau tra loi.")

    with self.lock:
      if wav_bytes:
        if heard_text and "KHONG_RO" not in heard_text.upper():
          hist_user = heard_text
        else:
          hist_user = "(Nguoi dung hoi bang giong noi)"
      else:
        hist_user = text_prompt
      self._history.append({"role": "user", "parts": [{"text": hist_user}]})
      self._history.append(
          {"role": "model", "parts": [{"text": full_text.strip()}]}
      )
      self._history = self._history[-8:]

    metrics_parts = []
    if mic_dur_s > 0:
      metrics_parts.append(f"Mic {mic_dur_s:.1f}s")
    if first_tok_s is not None:
      metrics_parts.append(f"Text {first_tok_s:.1f}s")
    metrics_parts.append(f"AI {vision_s:.1f}s")
    if aplay_state["first_audio_s"] is not None:
      metrics_parts.append(f"Loa {aplay_state['first_audio_s']:.1f}s")
    metrics_parts.append(f"tts={self.tts_backend}")
    if used_model != primary_model:
      metrics_parts.append(f"fallback={used_model}")

    with self.lock:
      self.last_metrics = " · ".join(metrics_parts)
    self._update_log(ai_log_id, text=full_text.strip(), meta=self.last_metrics)
    print(
        f"[AI] ({self.last_metrics}) Heard={heard_text!r} Answer: {full_text.strip()}",
        flush=True,
    )

    if tts_err:
      raise RuntimeError(f"TTS loi: {tts_err[0]}")

  def _greeting_cache_path(self, phrase: str) -> str:
    os.makedirs(VOICE_CACHE_DIR, exist_ok=True)
    voice = self.config.get("voice", "Kore")
    h = hashlib.md5(f"{voice}:{phrase}".encode("utf-8")).hexdigest()[:12]
    return os.path.join(VOICE_CACHE_DIR, f"greet_{h}.wav")

  def prewarm_phrase(self, phrase: str):
    if not phrase or not self.config.get("api_key", "").strip():
      return
    wav_path = self._greeting_cache_path(phrase)
    if os.path.isfile(wav_path):
      return
    with self._cache_lock:
      if os.path.isfile(wav_path):
        return
      tmp_wav = wav_path + ".tmp"
      try:
        self._synthesize_tts_to_wav(phrase, tmp_wav)
        if os.path.isfile(tmp_wav) and os.path.getsize(tmp_wav) > 100:
          os.replace(tmp_wav, wav_path)
          print(f"[AI] Pre-warmed voice cache: {phrase}", flush=True)
      except Exception as e:
        print(f"[AI] Pre-warm skip ({phrase}): {e}", flush=True)
        try:
          if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
        except OSError:
          pass

  def prewarm_name(self, name: str):
    name = (name or "").strip()
    if not name:
      return
    threading.Thread(
        target=self.prewarm_phrase, args=(f"Xin chào anh {name}!",), daemon=True
    ).start()

  def prewarm_all_async(self):
    def worker():
      time.sleep(3.0)
      phrases = ["Xin chào người lạ!", "Bạn chưa xác thực khuôn mặt!"]
      try:
        for p in self.state.face_db.list_people():
          n = str(p.get("name", "")).strip()
          if n:
            phrases.append(f"Xin chào anh {n}!")
      except Exception:
        pass
      for ph in phrases:
        while self.busy:
          time.sleep(2.0)
        self.prewarm_phrase(ph)

    threading.Thread(target=worker, daemon=True).start()

  def _speak_cached_greeting(self, phrase: str, is_known: bool):
    wav_path = self._greeting_cache_path(phrase)
    if not os.path.isfile(wav_path):
      self.prewarm_phrase(phrase)

    if os.path.isfile(wav_path):
      self._play_wav(wav_path)
      return

    freqs = (660.0, 880.0) if is_known else (420.0, 320.0)
    for freq in freqs:
      _write_beep_wav(BEEP_WAV_PATH, freq=freq, duration_s=0.18, volume=0.45)
      self._play_wav(BEEP_WAV_PATH)
      time.sleep(0.06)

  def on_faces_detected(self, faces: list[dict]):
    now = time.monotonic()
    if not faces:
      self._streak_key = ""
      self._streak_count = 0
      if (
          self._last_seen_any_t > 0
          and (now - self._last_seen_any_t) >= self._absent_reset_s
      ):
        self._greeted_session.clear()
      return

    self._last_seen_any_t = now

    target_key = ""
    phrase = ""
    is_known = False
    needed_streak = 2
    for f in faces:
      if f.get("known") is True and f.get("name"):
        name = str(f["name"]).strip()
        with self.lock:
          if name != self._verified_name:
            self._history.clear()
          self._verified_name = name
          self._verified_at = now
        target_key = f"known:{name}"
        phrase = f"Xin chào anh {name}!"
        is_known = True
        needed_streak = 2
        break
    if not target_key:
      for f in faces:
        if f.get("known") is False:
          target_key = "stranger"
          phrase = "Xin chào người lạ!"
          is_known = False
          needed_streak = 3
          break
    if not target_key:
      return

    if (
        target_key in self._greeted_session
        and (now - self._last_seen_by_key.get(target_key, 0.0))
        >= max(4.0, self._absent_reset_s)
    ):
      self._greeted_session.discard(target_key)
    self._last_seen_by_key[target_key] = now

    if target_key in self._greeted_session:
      return

    if target_key == self._streak_key:
      self._streak_count += 1
    else:
      self._streak_key = target_key
      self._streak_count = 1
    if self._streak_count < needed_streak:
      return

    with self.lock:
      if not self.config.get("auto_greet", True) or self.busy:
        return

    self._greeted_session.add(target_key)
    if is_known:
      self._greeted_session.add("stranger")
    self._last_greeted[target_key] = now

    def job():
      self._set_stage("speaking", f"Tu dong chao: {phrase}")
      with self.lock:
        self.last_prompt = "[Tu dong chao NPU]"
        self.last_answer = phrase
        self.last_time = time.strftime("%H:%M:%S")
        self.last_metrics = "Cache/TTS"
      self._append_log("system", "NPU", phrase, meta="Tự động chào")
      print(f"[AI] Auto-greet: {phrase}", flush=True)
      self._speak_cached_greeting(phrase, is_known)

    self._run_task(job)

  def _run_task(self, fn):
    with self.lock:
      if self.busy:
        return False, "Tro ly AI dang ban xu ly..."
      self.busy = True
      self.last_error = ""

    def wrapper():
      try:
        fn()
      except Exception as e:
        print(f"[AI] Error: {e}", flush=True)
        self._set_stage("error", f"Loi: {e}", err=str(e))
      finally:
        with self.lock:
          self.busy = False
          if self.stage != "error":
            self.stage = "idle"
            self.stage_text = "San sang"

    threading.Thread(target=wrapper, daemon=True).start()
    return True, "OK"

  def prewarm_live_async(self):
    def worker():
      time.sleep(1.5)
      if not self.config.get("use_live", True):
        return
      if not self.config.get("api_key", "").strip():
        return
      try:
        self.live.ensure_connected(
            self.config["api_key"],
            self.config["voice"],
            SYSTEM_PROMPT,
            timeout_s=12.0,
        )
      except Exception as e:
        print(f"[Live] Pre-connect skip: {e}", flush=True)

    threading.Thread(target=worker, daemon=True).start()

  def _live_receive_and_play(self, t_ref: float) -> tuple[float, float, str, bool]:
    aplay_proc = None
    first_audio_s = None
    answer_text = ""
    user_text = ""
    got_audio = False
    try:
      for ev in self.live.iter_turn_events(timeout_s=18.0):
        sc = ev.get("serverContent")
        if not isinstance(sc, dict):
          continue

        in_tr = sc.get("inputTranscription")
        if isinstance(in_tr, dict) and in_tr.get("text"):
          user_text += in_tr["text"]
          with self.lock:
            self.last_prompt = f"[Live] {user_text.strip()}"

        out_tr = sc.get("outputTranscription")
        if isinstance(out_tr, dict) and out_tr.get("text"):
          answer_text += out_tr["text"]
          with self.lock:
            self.last_answer = answer_text.strip()

        mt = sc.get("modelTurn")
        if isinstance(mt, dict):
          for p in mt.get("parts") or []:
            if p.get("text") and not p.get("thought") and not out_tr:
              answer_text += p["text"]
              with self.lock:
                self.last_answer = answer_text.strip()
            inline = p.get("inlineData") or p.get("inline_data")
            if not inline or not inline.get("data"):
              continue
            mime = (
                inline.get("mimeType")
                or inline.get("mime_type")
                or "audio/pcm;rate=24000"
            )
            raw = _strip_wav_header(base64.b64decode(inline["data"]))
            if not raw:
              continue
            if aplay_proc is None:
              rate = _parse_pcm_rate(mime, 24000)
              aplay_proc = self._open_raw_aplay(sample_rate=rate)
              first_audio_s = time.perf_counter() - t_ref
              self._set_stage("speaking", "LIVE: Dang phat ra loa 8 Ohm...")
            aplay_proc.stdin.write(raw)
            aplay_proc.stdin.flush()
            got_audio = True
    finally:
      if aplay_proc is not None:
        try:
          aplay_proc.stdin.close()
        except Exception:
          pass
        try:
          aplay_proc.wait(timeout=30)
        except Exception:
          aplay_proc.kill()

    if not got_audio:
      raise RuntimeError("Live API khong tra ve am thanh")
    total_s = time.perf_counter() - t_ref
    return (first_audio_s or total_s), total_s, answer_text.strip(), got_audio

  def _live_listen_and_speak(
      self, max_seconds: int, jpg_bytes: bytes | None, npu_summary: str
  ) -> tuple[bool, bytes | None]:
    arecord = shutil.which("arecord")
    if not arecord:
      raise RuntimeError("Khong tim thay lenh arecord tren Luckfox.")

    recorded_wav = None
    got_audio = False
    try:
      self._set_stage("thinking", "LIVE: Dang ket noi Gemini...")
      self.live.ensure_connected(
          self.config["api_key"],
          self.config["voice"],
          SYSTEM_PROMPT,
          timeout_s=10.0,
      )
      if jpg_bytes:
        self.live.send_image(jpg_bytes)
      if npu_summary:
        self.live.send_context_hint(npu_summary)

      try:
        _write_beep_wav(BEEP_WAV_PATH, freq=880.0, duration_s=0.08)
        self._play_wav(BEEP_WAV_PATH)
      except Exception:
        pass

      self._set_stage(
          "listening", f"LIVE: Dang nghe (toi da {max_seconds}s)..."
      )
      dev = self.config.get("rec_dev", "default")
      sample_rate = 16000
      chunk_ms = 100
      chunk_bytes = int(sample_rate * 2 * chunk_ms / 1000)  # 3200 bytes
      max_chunks = max(15, int(max_seconds * 1000 / chunk_ms))

      cmd = [
          arecord,
          "-q",
          "-t",
          "raw",
          "-f",
          "S16_LE",
          "-r",
          str(sample_rate),
          "-c",
          "1",
          "-d",
          str(max_seconds),
      ]
      if dev and dev != "default":
        cmd += ["-D", dev]

      t0 = time.perf_counter()
      proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
      pcm = bytearray()
      ambient_samples = []
      speech_started = False
      speech_chunks = 0
      silent_after_speech = 0

      try:
        for i in range(max_chunks):
          chunk = proc.stdout.read(chunk_bytes)
          if not chunk:
            break
          pcm.extend(chunk)
          self.live.send_audio_pcm(chunk, sample_rate=sample_rate)

          rms = _pcm_rms(chunk)
          if i < 3:
            ambient_samples.append(rms)
            continue
          noise_floor = (
              sum(ambient_samples) / len(ambient_samples)
              if ambient_samples
              else 250.0
          )
          start_thr = max(noise_floor * 1.65, 320.0)
          stop_thr = max(noise_floor * 1.25, 220.0)
          if not speech_started:
            if rms >= start_thr:
              speech_started = True
              speech_chunks = 1
              silent_after_speech = 0
          else:
            if rms >= stop_thr:
              speech_chunks += 1
              silent_after_speech = 0
            else:
              silent_after_speech += 1
              if speech_chunks >= 3 and silent_after_speech >= 6 and i >= 11:
                break
      finally:
        if proc.poll() is None:
          proc.terminate()
          try:
            proc.wait(timeout=1.5)
          except subprocess.TimeoutExpired:
            proc.kill()

      mic_dur = time.perf_counter() - t0
      if len(pcm) < chunk_bytes * 2:
        raise RuntimeError("Khong doc duoc am thanh tu mic")
      if len(pcm) >= chunk_bytes * 3:
        recorded_wav = _pcm_to_wav_bytes(bytes(pcm), sample_rate=sample_rate)
        try:
          with open(MIC_WAV_PATH, "wb") as f:
            f.write(recorded_wav)
        except OSError:
          pass

      try:
        _write_beep_wav(BEEP_WAV_PATH, freq=520.0, duration_s=0.06)
        self._play_wav(BEEP_WAV_PATH)
      except Exception:
        pass

      self._set_stage("thinking", "LIVE: Dang cho phan hoi...")
      self.live.send_audio_end()
      t_after_mic = time.perf_counter()

      with self.lock:
        self.last_prompt = f"[Live {mic_dur:.1f}s + Anh camera]"
        self.last_answer = ""
        self.last_time = time.strftime("%H:%M:%S")
        self.last_metrics = ""

      first_audio_s, total_s, ans, got_audio = self._live_receive_and_play(
          t_after_mic
      )
      with self.lock:
        self.last_metrics = (
            f"LIVE · Mic {mic_dur:.1f}s · Loa {first_audio_s:.1f}s · Tong"
            f" {total_s:.1f}s"
        )
      print(f"[Live] ({self.last_metrics}) Answer: {ans}", flush=True)
      return True, recorded_wav
    except Exception as e:
      self.live.close()
      if got_audio:
        raise
      print(f"[AI] Live API fallback sang REST: {e}", flush=True)
      return False, recorded_wav

  def _live_text_and_speak(
      self, prompt: str, jpg_bytes: bytes | None, npu_summary: str
  ) -> bool:
    got_audio = False
    try:
      self._set_stage("thinking", "LIVE: Dang ket noi Gemini...")
      self.live.ensure_connected(
          self.config["api_key"],
          self.config["voice"],
          SYSTEM_PROMPT,
          timeout_s=10.0,
      )
      full_prompt = f"{prompt}\n({npu_summary})" if npu_summary else prompt
      with self.lock:
        self.last_prompt = prompt
        self.last_answer = ""
        self.last_time = time.strftime("%H:%M:%S")
        self.last_metrics = ""

      t0 = time.perf_counter()
      self._set_stage("thinking", "LIVE: Dang hoi Gemini...")
      self.live.send_text_turn(full_prompt, jpg_bytes=jpg_bytes)
      first_audio_s, total_s, ans, got_audio = self._live_receive_and_play(t0)
      with self.lock:
        self.last_metrics = f"LIVE · Loa {first_audio_s:.1f}s · Tong {total_s:.1f}s"
      print(f"[Live] ({self.last_metrics}) Answer: {ans}", flush=True)
      return True
    except Exception as e:
      self.live.close()
      if got_audio:
        raise
      print(f"[AI] Live API fallback sang REST: {e}", flush=True)
      return False

  def _check_face_gate(self) -> tuple[bool, str, str]:
    with self.lock:
      face_lock = bool(self.config.get("face_lock", True))
    verified_name, _ = self.get_verified_user()
    if face_lock and not verified_name:
      def deny_job():
        self._set_stage(
            "error",
            "Chua xac thuc khuon mat!",
            err="Vui long dua khuon mat da dang ky vao camera truoc khi hoi!",
        )
        self._speak_cached_greeting("Bạn chưa xác thực khuôn mặt!", False)

      self._run_task(deny_job)
      return False, "", "Chua xac thuc khuon mat da dang ky!"
    return True, verified_name, ""

  def start_listen_and_ask(
      self, seconds: int | None = None, with_image: bool = False
  ) -> tuple[bool, str]:
    ok_gate, verified_name, gate_msg = self._check_face_gate()
    if not ok_gate:
      return False, gate_msg

    sec = int(seconds) if seconds else int(self.config.get("record_sec", 4))
    sec = max(2, min(10, sec))

    def job():
      raw_jpg, npu_summary = self._get_latest_frame_and_npu()
      use_img = bool(with_image or self.config.get("send_image", False))
      jpg_bytes = raw_jpg if use_img else None
      wav_bytes = None
      if self.config.get("use_live", False):
        ok, wav_bytes = self._live_listen_and_speak(sec, jpg_bytes, npu_summary)
        if ok:
          return

      mic_dur = float(sec)
      mic_info = ""
      if wav_bytes is None:
        try:
          _write_beep_wav(BEEP_WAV_PATH, freq=880.0, duration_s=0.10)
          self._play_wav(BEEP_WAV_PATH)
        except Exception:
          pass

        self._set_stage(
            "listening", f"Dang nghe (toi da {sec}s, tu dung khi ngung noi)..."
        )
        wav_bytes, mic_dur, peak, rms = self._record_wav_vad(sec)
        mic_info = f"16kHz · {mic_dur:.1f}s · rms={rms} · peak={peak}"

        try:
          _write_beep_wav(BEEP_WAV_PATH, freq=520.0, duration_s=0.08)
          self._play_wav(BEEP_WAV_PATH)
        except Exception:
          pass

      self._set_stage("thinking", "Dang hoi dap Gemini...")
      lbl = f"[Giong noi {mic_dur:.1f}s" + (
          " + Anh camera]" if use_img else "]"
      )
      self._ask_and_speak_streaming(
          jpg_bytes=jpg_bytes,
          wav_bytes=wav_bytes,
          text_prompt="",
          npu_summary=npu_summary,
          speak=True,
          prompt_label=lbl,
          mic_dur_s=mic_dur,
          verified_name=verified_name,
          mic_info=mic_info,
      )

    return self._run_task(job)

  def start_text_ask(
      self, prompt: str, speak: bool = True, with_image: bool = False
  ) -> tuple[bool, str]:
    prompt = prompt.strip()
    if not prompt:
      return False, "Hay nhap cau hoi!"

    ok_gate, verified_name, gate_msg = self._check_face_gate()
    if not ok_gate:
      return False, gate_msg

    def job():
      raw_jpg, npu_summary = self._get_latest_frame_and_npu()
      use_img = bool(with_image or self.config.get("send_image", False))
      jpg_bytes = raw_jpg if use_img else None
      if self.config.get("use_live", False) and speak:
        if self._live_text_and_speak(prompt, jpg_bytes, npu_summary):
          return
      self._set_stage("thinking", "Dang hoi dap Gemini...")
      self._ask_and_speak_streaming(
          jpg_bytes=jpg_bytes,
          wav_bytes=None,
          text_prompt=prompt,
          npu_summary=npu_summary,
          speak=speak,
          prompt_label=prompt,
          verified_name=verified_name,
      )

    return self._run_task(job)

  def start_test_speaker(self) -> tuple[bool, str]:
    def job():
      self._set_stage("speaking", "Dang phat am thanh test ra loa...")
      _write_beep_wav(BEEP_WAV_PATH, freq=660.0, duration_s=0.20, volume=0.45)
      self._play_wav(BEEP_WAV_PATH)
      time.sleep(0.08)
      _write_beep_wav(BEEP_WAV_PATH, freq=880.0, duration_s=0.25, volume=0.45)
      self._play_wav(BEEP_WAV_PATH)

    return self._run_task(job)

  def start_test_mic(self) -> tuple[bool, str]:
    def job():
      self._set_stage("listening", "Test Mic: Dang thu am 3s...")
      self._record_wav_fixed(MIC_WAV_PATH, 3)
      self._set_stage("speaking", "Test Mic: Dang phat lai ra loa...")
      self._play_wav(MIC_WAV_PATH)

    return self._run_task(job)
