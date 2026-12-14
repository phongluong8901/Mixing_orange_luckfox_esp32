import cv2
import numpy as np


class DepthPostprocessor:
    """Postprocessing and visualization for MiDaS v2 (256x256 -> Inferno colormap)."""

    def __init__(self, input_size: int = 256):
        self.input_size = input_size

    def decode_noe(self, raw_pred, orig_w: int, orig_h: int):
        depth = np.reshape(raw_pred, (self.input_size, self.input_size)).astype(np.float32)
        d_min = float(depth.min())
        d_max = float(depth.max())
        norm = (depth - d_min) / (d_max - d_min + 1e-6) * 255.0
        depth_u8 = cv2.resize(norm.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        return depth_u8, depth_color

    @staticmethod
    def compose_side_by_side(left_bgr, depth_color, left_title="RGB + AI", right_title="MiDaS v2 Depth 3D"):
        """Combine annotated RGB (left) and Inferno Depth Map (right)."""
        h, w = left_bgr.shape[:2]
        half_w = w // 2
        half_h = h // 2
        left_s = cv2.resize(left_bgr, (half_w, half_h))
        right_s = cv2.resize(depth_color, (half_w, half_h))
        cv2.putText(left_s, left_title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(right_s, right_title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return np.hstack([left_s, right_s])

    @staticmethod
    def compose_depth_with_pip(orig_bgr, depth_color):
        """Full-screen depth map with a small RGB Picture-in-Picture preview in bottom-right."""
        h, w = depth_color.shape[:2]
        out = depth_color.copy()
        pip_w, pip_h = w // 4, h // 4
        pip = cv2.resize(orig_bgr, (pip_w, pip_h))
        cv2.rectangle(pip, (0, 0), (pip_w - 1, pip_h - 1), (255, 255, 255), 2)
        out[h - pip_h - 12:h - 12, w - pip_w - 12:w - 12] = pip
        cv2.putText(out, "MiDaS v2 Depth 3D (Bright = Near)", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out
