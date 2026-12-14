import cv2
import numpy as np


class HumanSegPostprocessor:
    """Fast person segmentation + background blur (Zoom-style bokeh) for pphuanseg.cix (192x192)."""

    def __init__(self, input_size: int = 192):
        self.input_size = input_size

    def decode_noe(self, raw_pred, orig_w: int, orig_h: int):
        logits = np.reshape(raw_pred, (self.input_size, self.input_size, 2)).astype(np.float32)
        # Softmax over 2 classes (0 = background, 1 = human)
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        prob_human = e[:, :, 1] / (e[:, :, 0] + e[:, :, 1] + 1e-6)
        mask_f = cv2.resize(prob_human, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return mask_f

    @staticmethod
    def draw(frame, mask_f, threshold: float = 0.5) -> tuple:
        """Apply smooth background blur (bokeh) + subtle outline on person silhouette."""
        human_bin = (mask_f > threshold).astype(np.uint8)
        human_ratio = round(float(human_bin.mean()) * 100.0, 1)

        # Smooth blurred background (fast downsample -> blur -> upsample)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 4, h // 4))
        small_blur = cv2.GaussianBlur(small, (15, 15), 0)
        bg_blur = cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)

        alpha = np.clip((mask_f - 0.35) / 0.30, 0.0, 1.0)[..., None]
        out = (frame.astype(np.float32) * alpha + bg_blur.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

        # Subtle glowing contour around person
        contours, _ = cv2.findContours(human_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(out, contours, -1, (56, 189, 248), 2, cv2.LINE_AA)

        summary = []
        if human_ratio > 1.0:
            ys, xs = np.where(human_bin > 0)
            summary.append({
                "label": f"Human Mask ({human_ratio}%)",
                "conf": round(float(mask_f[human_bin > 0].mean()) * 100.0, 1),
                "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            })
        return out, summary
