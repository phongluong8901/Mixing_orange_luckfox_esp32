import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)
SAMPLE_VIDEO_PATH = os.path.join(UPLOADS_DIR, "sample_dashcam.mp4")

# Tự động phát sample_dashcam.mp4 nếu có sẵn, hoặc chờ ESP32_TCP
DEFAULT_SOURCE = "VIDEO" if os.path.exists(SAMPLE_VIDEO_PATH) else "ESP32_TCP"
ESP32_TCP_HOST = "0.0.0.0"
ESP32_TCP_PORT = 9001

# Model paths (CIX NPU .cix)
MODELS_DIR = os.path.join(BASE_DIR, "models")
CIX_DEPTH_MODEL = os.path.join(MODELS_DIR, "MiDaS_v2.cix")
CIX_DETECT_MODEL = os.path.join(MODELS_DIR, "yolov8n.cix")

# AI & FSD settings
DEFAULT_CONF_THRES = 0.35
DEFAULT_IOU_THRES = 0.45
INPUT_SIZE = 640
DEPTH_INPUT_SIZE = 256
JPEG_QUALITY = 80

# Khoảng cách cảnh báo & né xe (mét)
DEFAULT_WARN_DIST_M = 13.0
DEFAULT_DANGER_DIST_M = 6.5
