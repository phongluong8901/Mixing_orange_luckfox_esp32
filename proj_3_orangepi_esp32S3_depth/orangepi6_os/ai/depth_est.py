import json
import os
import cv2
import numpy as np

from ai.yolo_detect import COCO_CLASSES


COLORMAP_MAP = {
    "INFERNO": cv2.COLORMAP_INFERNO,
    "TURBO": cv2.COLORMAP_TURBO,
    "MAGMA": cv2.COLORMAP_MAGMA,
    "JET": cv2.COLORMAP_JET,
}


class DepthCalibrator:
    """
    Chuyển đổi giá trị MiDaS relative inverse depth (r) sang khoảng cách thực (cm):
        1 / D_cm = a * r + b   =>   D_cm = 1 / (a * r + b)

    - Chưa calib (0 điểm): ước lượng tương đối với hệ số mặc định (chỉ để tham khảo).
    - 1 điểm (r1, D1): b = 0, a = 1 / (D1 * r1)  => D = (D1 * r1) / r.
    - 2+ điểm: hồi quy tuyến tính least-squares trên (r_i, 1 / D_i).
    """

    DEFAULT_SCALE_K = 45000.0  # Heuristic mặc định khi chưa calib

    def __init__(self, calib_file: str):
        self.calib_file = calib_file
        self.points = []  # list[{"raw": float, "dist_cm": float}]
        self.a = 1.0 / self.DEFAULT_SCALE_K
        self.b = 0.0
        self.calibrated = False
        self._load()

    def _load(self):
        if not self.calib_file or not os.path.exists(self.calib_file):
            return
        try:
            with open(self.calib_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            pts = data.get("points", [])
            if isinstance(pts, list):
                self.points = [
                    {"raw": float(p["raw"]), "dist_cm": float(p["dist_cm"])}
                    for p in pts
                    if float(p.get("raw", 0)) > 1e-6 and float(p.get("dist_cm", 0)) > 0
                ]
                self._refit()
        except Exception as e:
            print(f"[DepthCalibrator] Khong doc duoc file calib: {e}")

    def _save(self):
        if not self.calib_file:
            return
        try:
            with open(self.calib_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "points": self.points,
                        "a": self.a,
                        "b": self.b,
                        "calibrated": self.calibrated,
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            print(f"[DepthCalibrator] Khong luu duoc file calib: {e}")

    def _refit(self):
        n = len(self.points)
        if n == 0:
            self.a = 1.0 / self.DEFAULT_SCALE_K
            self.b = 0.0
            self.calibrated = False
            return

        if n == 1:
            r1 = self.points[0]["raw"]
            d1 = self.points[0]["dist_cm"]
            self.a = 1.0 / max(r1 * d1, 1e-6)
            self.b = 0.0
            self.calibrated = True
            return

        raws = np.array([p["raw"] for p in self.points], dtype=np.float64)
        inv_d = np.array([1.0 / p["dist_cm"] for p in self.points], dtype=np.float64)

        if np.std(raws) < 1e-5:
            mean_r = float(np.mean(raws))
            mean_inv_d = float(np.mean(inv_d))
            self.a = mean_inv_d / max(mean_r, 1e-6)
            self.b = 0.0
        else:
            slope, intercept = np.polyfit(raws, inv_d, 1)
            if slope <= 1e-9:
                # Fallback an toàn nếu người dùng nhập điểm ngược chiều
                mean_k = float(np.mean(raws * np.array([p["dist_cm"] for p in self.points])))
                self.a = 1.0 / max(mean_k, 1e-6)
                self.b = 0.0
            else:
                self.a = float(slope)
                self.b = float(intercept)
        self.calibrated = True

    def add_point(self, raw_val: float, dist_cm: float):
        raw_val = float(raw_val)
        dist_cm = float(dist_cm)
        if raw_val <= 1e-6 or dist_cm <= 1.0:
            raise ValueError("Gia tri raw depth hoac khoang cach khong hop le")
        self.points.append({"raw": round(raw_val, 2), "dist_cm": round(dist_cm, 1)})
        self._refit()
        self._save()

    def clear(self):
        self.points = []
        self._refit()
        self._save()

    def raw_to_cm(self, raw_val: float) -> float:
        inv_d = self.a * float(raw_val) + self.b
        if inv_d <= 1e-5:
            return 1500.0
        dist_cm = 1.0 / inv_d
        return float(np.clip(dist_cm, 5.0, 1500.0))

    def to_dict(self) -> dict:
        return {
            "calibrated": self.calibrated,
            "point_count": len(self.points),
            "points": self.points,
            "a": self.a,
            "b": self.b,
        }


def fmt_dist(cm: float) -> str:
    if cm >= 100.0:
        return f"{cm / 100.0:.2f}m"
    return f"{cm:.0f}cm"


def dist_color_bgr(cm: float, warn_cm: float):
    if cm <= warn_cm:
        return (60, 60, 255)      # Đỏ (Nguy hiểm / Rất gần)
    if cm <= warn_cm * 2.0:
        return (0, 190, 255)      # Vàng cam (Trung bình)
    return (80, 230, 110)         # Xanh lá (An toàn)


class DepthEstimator:
    """Postprocessing, distance measurement, obstacle radar, and visualization for MiDaS v2."""

    def __init__(self, input_size: int = 256, calib_file: str = ""):
        self.input_size = input_size
        self.calibrator = DepthCalibrator(calib_file)
        self._ema_probe_raw = None
        self._ema_alpha = 0.35

    def decode_raw(self, raw_pred):
        """Trả về mảng float32 (256x256) giá trị inverse depth thô từ MiDaS v2."""
        depth_raw = np.reshape(raw_pred, (self.input_size, self.input_size)).astype(np.float32)
        return depth_raw

    def colorize(self, depth_raw: np.ndarray, orig_w: int, orig_h: int, cmap_name: str = "INFERNO"):
        """Tạo ảnh heatmap màu từ bản đồ depth thô (sáng/nóng = gần, tối/lạnh = xa)."""
        # Dùng percentile 2..98 để tránh 1 vài pixel nhiễu làm chớp màu
        lo = float(np.percentile(depth_raw, 2))
        hi = float(np.percentile(depth_raw, 98))
        norm = np.clip((depth_raw - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 255.0
        depth_u8 = cv2.resize(norm.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        cv_cmap = COLORMAP_MAP.get(cmap_name.upper(), cv2.COLORMAP_INFERNO)
        depth_color = cv2.applyColorMap(depth_u8, cv_cmap)
        return depth_u8, depth_color

    def sample_point(self, depth_raw: np.ndarray, nx: float, ny: float, radius: int = 4) -> dict:
        """Đo khoảng cách tại tọa độ chuẩn hóa (nx, ny) trong [0, 1]."""
        h, w = depth_raw.shape
        cx = int(np.clip(round(nx * (w - 1)), 0, w - 1))
        cy = int(np.clip(round(ny * (h - 1)), 0, h - 1))
        y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
        x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)

        raw_med = float(np.median(depth_raw[y1:y2, x1:x2]))
        if self._ema_probe_raw is None:
            self._ema_probe_raw = raw_med
        else:
            self._ema_probe_raw = self._ema_alpha * raw_med + (1.0 - self._ema_alpha) * self._ema_probe_raw

        dist_cm = self.calibrator.raw_to_cm(self._ema_probe_raw)
        return {
            "nx": round(float(nx), 4),
            "ny": round(float(ny), 4),
            "raw": round(self._ema_probe_raw, 2),
            "raw_instant": round(raw_med, 2),
            "dist_cm": round(dist_cm, 1),
            "dist_m": round(dist_cm / 100.0, 2),
        }

    def compute_zones(self, depth_raw: np.ndarray, warn_cm: float) -> dict:
        """Đo vật cản gần nhất (90th percentile) ở 3 vùng Trái / Giữa / Phải."""
        h, w = depth_raw.shape
        y1, y2 = int(h * 0.22), int(h * 0.85)
        thirds = [(0, w // 3), (w // 3, 2 * w // 3), (2 * w // 3, w)]
        names = ("left", "center", "right")
        result = {}
        for name, (x1, x2) in zip(names, thirds):
            patch = depth_raw[y1:y2, x1:x2]
            raw_p90 = float(np.percentile(patch, 90))
            cm = self.calibrator.raw_to_cm(raw_p90)
            status = "DANGER" if cm <= warn_cm else ("WARN" if cm <= warn_cm * 2.0 else "SAFE")
            result[name] = {
                "dist_cm": round(cm, 1),
                "dist_m": round(cm / 100.0, 2),
                "raw": round(raw_p90, 2),
                "status": status,
            }
        return result

    def attach_object_distances(self, depth_raw: np.ndarray, dets: list, orig_w: int, orig_h: int, warn_cm: float) -> list:
        """Gắn khoảng cách (cm/m) vào từng bounding box YOLO bằng median lõi 50% của box."""
        dh, dw = depth_raw.shape
        enriched = []
        for det in dets:
            if isinstance(det, dict):
                x1, y1, x2, y2 = det["box"]
                conf = float(det["conf"])
                label = det["label"]
            else:
                x1, y1, x2, y2, conf, cls_id = det
                label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            # Lấy phần lõi giữa (25%..75%) của bbox để tránh nền phía sau
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            cx1 = int(np.clip((x1 + bw * 0.25) / orig_w * dw, 0, dw - 1))
            cx2 = int(np.clip((x2 - bw * 0.25) / orig_w * dw, cx1 + 1, dw))
            cy1 = int(np.clip((y1 + bh * 0.25) / orig_h * dh, 0, dh - 1))
            cy2 = int(np.clip((y2 - bh * 0.25) / orig_h * dh, cy1 + 1, dh))

            raw_val = float(np.median(depth_raw[cy1:cy2, cx1:cx2]))
            cm = self.calibrator.raw_to_cm(raw_val)
            status = "DANGER" if cm <= warn_cm else ("WARN" if cm <= warn_cm * 2.0 else "SAFE")
            enriched.append({
                "label": label,
                "conf": round(float(conf) * 100.0, 1),
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "dist_cm": round(cm, 1),
                "dist_m": round(cm / 100.0, 2),
                "raw": round(raw_val, 2),
                "status": status,
            })
        enriched.sort(key=lambda o: o["dist_cm"])
        return enriched

    @staticmethod
    def draw_objects(img, objects: list, warn_cm: float):
        for obj in objects:
            x1, y1, x2, y2 = obj["box"]
            cm = obj["dist_cm"]
            color = dist_color_bgr(cm, warn_cm)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            text = f"{obj['label']} {fmt_dist(cm)}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(y1 - 6, th + 6)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
            cv2.putText(img, text, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)

    @staticmethod
    def draw_crosshair(img, probe: dict, warn_cm: float, calibrated: bool):
        h, w = img.shape[:2]
        px = int(np.clip(round(probe["nx"] * (w - 1)), 0, w - 1))
        py = int(np.clip(round(probe["ny"] * (h - 1)), 0, h - 1))
        color = dist_color_bgr(probe["dist_cm"], warn_cm)

        # Vẽ tâm ngắm (reticle)
        r = 12
        cv2.circle(img, (px, py), r, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (px, py), 3, color, -1, cv2.LINE_AA)
        cv2.line(img, (px - r - 6, py), (px - r + 2, py), (255, 255, 255), 2)
        cv2.line(img, (px + r - 2, py), (px + r + 6, py), (255, 255, 255), 2)
        cv2.line(img, (px, py - r - 6), (px, py - r + 2), (255, 255, 255), 2)
        cv2.line(img, (px, py + r - 2), (px, py + r + 6), (255, 255, 255), 2)

        tag = f"{fmt_dist(probe['dist_cm'])}" if calibrated else f"~{fmt_dist(probe['dist_cm'])}*"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        tx = px + 16 if px + tw + 26 < w else px - tw - 22
        ty = py - 10 if py - th - 16 > 0 else py + th + 18
        cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 6, ty + 5), (15, 20, 30), -1)
        cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 6, ty + 5), color, 2)
        cv2.putText(img, tag, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def draw_colorbar(depth_img, cmap_name: str = "INFERNO"):
        h, w = depth_img.shape[:2]
        bar_w = 14
        bar_h = min(180, h - 60)
        if bar_h < 60:
            return
        x0 = w - bar_w - 14
        y0 = (h - bar_h) // 2
        grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
        grad = np.repeat(grad, bar_w, axis=1)
        cv_cmap = COLORMAP_MAP.get(cmap_name.upper(), cv2.COLORMAP_INFERNO)
        bar = cv2.applyColorMap(grad, cv_cmap)
        depth_img[y0:y0 + bar_h, x0:x0 + bar_w] = bar
        cv2.rectangle(depth_img, (x0, y0), (x0 + bar_w, y0 + bar_h), (255, 255, 255), 1)
        cv2.putText(depth_img, "GAN", (x0 - 12, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(depth_img, "XA", (x0 - 4, y0 + bar_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    def compose(self, rgb_annotated, depth_color, probe: dict, warn_cm: float, view: str = "SIDE_BY_SIDE", cmap_name: str = "INFERNO"):
        """Kết hợp khung hình theo chế độ xem được chọn."""
        calibrated = self.calibrator.calibrated
        view = view.upper()

        if view == "OVERLAY":
            blended = cv2.addWeighted(rgb_annotated, 0.55, depth_color, 0.45, 0)
            self.draw_crosshair(blended, probe, warn_cm, calibrated)
            self.draw_colorbar(blended, cmap_name)
            return blended

        if view == "DEPTH_PIP":
            out = depth_color.copy()
            self.draw_crosshair(out, probe, warn_cm, calibrated)
            self.draw_colorbar(out, cmap_name)
            h, w = out.shape[:2]
            pip_w, pip_h = w // 4, h // 4
            pip = cv2.resize(rgb_annotated, (pip_w, pip_h))
            cv2.rectangle(pip, (0, 0), (pip_w - 1, pip_h - 1), (255, 255, 255), 2)
            out[h - pip_h - 10:h - 10, 10:10 + pip_w] = pip
            return out

        # Default: SIDE_BY_SIDE (RGB trái | Depth Map phải)
        left = rgb_annotated.copy()
        right = depth_color.copy()
        self.draw_crosshair(left, probe, warn_cm, calibrated)
        self.draw_crosshair(right, probe, warn_cm, calibrated)
        self.draw_colorbar(right, cmap_name)
        cv2.putText(left, "RGB + Distance", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, f"Depth Map ({cmap_name})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        return np.hstack([left, right])
