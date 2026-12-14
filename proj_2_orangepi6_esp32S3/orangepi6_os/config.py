import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Camera settings: "ESP32_TCP" (ESP32-S3 qua Wi-Fi TCP :9001) | "USB" (/dev/videoX)
CAMERA_SOURCE = "ESP32_TCP"
ESP32_TCP_HOST = "0.0.0.0"
ESP32_TCP_PORT = 9001

CAMERA_DEVICE_ID = 3
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Model paths (all lightweight real-time NPU models)
MODELS_DIR = os.path.join(BASE_DIR, "models")
ONNX_DETECT_MODEL = os.path.join(MODELS_DIR, "yolov8n_int8.onnx")
CIX_DETECT_MODEL = os.path.join(MODELS_DIR, "yolov8n.cix")
CIX_POSE_MODEL = os.path.join(MODELS_DIR, "yolov8s-pose.cix")
CIX_HUMAN_SEG_MODEL = os.path.join(MODELS_DIR, "pphuanseg.cix")
CIX_DEPTH_MODEL = os.path.join(MODELS_DIR, "MiDaS_v2.cix")

# Default inference settings
DEFAULT_MODE = "SEG_DEPTH"  # SEG_DEPTH | SEG | DEPTH | DUAL | POSE | NOE | CPU
DEFAULT_CONF_THRES = 0.40
DEFAULT_IOU_THRES = 0.45
INPUT_SIZE = 640
HUMAN_SEG_SIZE = 192
DEPTH_INPUT_SIZE = 256
JPEG_QUALITY = 80
