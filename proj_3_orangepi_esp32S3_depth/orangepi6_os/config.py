import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Camera source: "ESP32_TCP" (ESP32-S3 qua Wi-Fi TCP :9001) | "USB" (/dev/videoX)
CAMERA_SOURCE = "ESP32_TCP"
ESP32_TCP_HOST = "0.0.0.0"
ESP32_TCP_PORT = 9001

# Fallback USB camera settings
CAMERA_DEVICE_ID = 3
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Model paths (CIX NPU .cix)
MODELS_DIR = os.path.join(BASE_DIR, "models")
CIX_DEPTH_MODEL = os.path.join(MODELS_DIR, "MiDaS_v2.cix")
CIX_DETECT_MODEL = os.path.join(MODELS_DIR, "yolov8n.cix")

# Persistent calibration file
CALIB_FILE = os.path.join(BASE_DIR, "depth_calib.json")

# Default Depth & Distance settings
DEFAULT_MODE = "DEPTH_OBJ"     # DEPTH_OBJ (MiDaS + YOLO Distance) | DEPTH (Pure MiDaS)
DEFAULT_VIEW = "SIDE_BY_SIDE"  # SIDE_BY_SIDE | DEPTH_PIP | OVERLAY
DEFAULT_COLORMAP = "INFERNO"   # INFERNO | TURBO | MAGMA | JET
DEFAULT_WARN_CM = 60.0         # Ngưỡng cảnh báo vật cản gần (cm)

DEFAULT_CONF_THRES = 0.40
DEFAULT_IOU_THRES = 0.45
INPUT_SIZE = 640
DEPTH_INPUT_SIZE = 256
JPEG_QUALITY = 82
