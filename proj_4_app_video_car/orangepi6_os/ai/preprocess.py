import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def preprocess_letterbox(frame, input_size: int = 640):
    """Standard YOLOv8 letterbox (pad 114) + BGR->RGB + [0,1] float32 + NCHW."""
    h, w = frame.shape[:2]
    scale = min(input_size / w, input_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    dw, dh = (input_size - nw) // 2, (input_size - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = resized
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[np.newaxis, ...])
    return blob, scale, dw, dh


def preprocess_resize_bgr(frame, input_size: int = 640):
    """Direct BGR resize + [0,1] float32 + NCHW (used by CIX yolov8n.cix)."""
    resized = cv2.resize(frame, (input_size, input_size))
    blob = resized.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[np.newaxis, ...])


def preprocess_imagenet(frame, target_size: int = 192):
    """BGR->RGB + resize + [0,1] + ImageNet mean/std + NCHW (used by PP-HumanSeg)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[np.newaxis, ...])


def preprocess_midas(frame, target_size: int = 256):
    """BGR->RGB + resize 256x256 + [0,1] float32 + NCHW (used by MiDaS v2)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    blob = resized.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[np.newaxis, ...])
