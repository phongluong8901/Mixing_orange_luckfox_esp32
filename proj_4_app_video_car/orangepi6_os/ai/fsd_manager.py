import os
import time
import threading
from collections import deque
import cv2
import numpy as np

from ai.preprocess import preprocess_resize_bgr, preprocess_midas
from ai.yolo_detect import YOLODetectPostprocessor, COCO_CLASSES

ROAD_CLASSES = {
    "car": ("car", 1.85),
    "truck": ("truck", 2.55),
    "bus": ("bus", 2.6),
    "motorcycle": ("moto", 0.85),
    "bicycle": ("bike", 0.7),
    "person": ("person", 0.55),
    "traffic light": ("light", 0.4),
    "stop sign": ("sign", 0.6),
}

VEHICLE_TYPES = {"car", "truck", "bus", "moto", "bike"}


class LaneTracker:
    """Phát hiện vạch kẻ đường (trắng + vàng) bằng HLS + HoughLinesP + làm mượt EMA."""

    def __init__(self):
        self.left_fit = None   # (x_bottom, x_top)
        self.right_fit = None  # (x_bottom, x_top)
        self.alpha = 0.28
        self.lane_offset_m = 0.0
        self.lane_curve = 0.0
        self.lanes_found = 0

    def detect(self, frame):
        h, w = frame.shape[:2]
        y_top = int(h * 0.62)
        y_bot = h

        # Lọc màu vạch trắng và vạch vàng trong không gian HLS
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white_mask = cv2.inRange(hls, np.array([0, 195, 0]), np.array([180, 255, 90]))
        yellow_mask = cv2.inRange(hls, np.array([14, 90, 95]), np.array([38, 255, 255]))
        combined = cv2.bitwise_or(white_mask, yellow_mask)

        # Mask vùng ROI mặt đường hình thang
        roi_mask = np.zeros_like(combined)
        poly = np.array([[
            (int(w * 0.05), y_bot),
            (int(w * 0.40), y_top),
            (int(w * 0.60), y_top),
            (int(w * 0.95), y_bot),
        ]], dtype=np.int32)
        cv2.fillPoly(roi_mask, poly, 255)
        masked = cv2.bitwise_and(combined, roi_mask)

        blur = cv2.GaussianBlur(masked, (5, 5), 0)
        edges = cv2.Canny(blur, 45, 140)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=22, minLineLength=24, maxLineGap=40)

        left_pts = []
        right_pts = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                if abs(x2 - x1) < 2:
                    continue
                slope = (y2 - y1) / float(x2 - x1)
                length = float(np.hypot(x2 - x1, y2 - y1))
                if -2.2 < slope < -0.38 and x1 < w * 0.56 and x2 < w * 0.56:
                    left_pts.append((slope, y1 - slope * x1, length))
                elif 0.38 < slope < 2.2 and x1 > w * 0.44 and x2 > w * 0.44:
                    right_pts.append((slope, y1 - slope * x1, length))

        found = 0
        if left_pts:
            ws = np.array([p[2] for p in left_pts])
            m = float(np.average([p[0] for p in left_pts], weights=ws))
            b = float(np.average([p[1] for p in left_pts], weights=ws))
            xb = float(np.clip((y_bot - b) / m, -w * 0.1, w * 0.48))
            xt = float(np.clip((y_top - b) / m, w * 0.25, w * 0.50))
            if self.left_fit is None:
                self.left_fit = (xb, xt)
            else:
                self.left_fit = (
                    self.alpha * xb + (1 - self.alpha) * self.left_fit[0],
                    self.alpha * xt + (1 - self.alpha) * self.left_fit[1],
                )
            found += 1

        if right_pts:
            ws = np.array([p[2] for p in right_pts])
            m = float(np.average([p[0] for p in right_pts], weights=ws))
            b = float(np.average([p[1] for p in right_pts], weights=ws))
            xb = float(np.clip((y_bot - b) / m, w * 0.52, w * 1.1))
            xt = float(np.clip((y_top - b) / m, w * 0.50, w * 0.75))
            if self.right_fit is None:
                self.right_fit = (xb, xt)
            else:
                self.right_fit = (
                    self.alpha * xb + (1 - self.alpha) * self.right_fit[0],
                    self.alpha * xt + (1 - self.alpha) * self.right_fit[1],
                )
            found += 1

        # Fallback mặc định nếu chưa bắt được làn
        lx_b, lx_t = self.left_fit if self.left_fit else (w * 0.18, w * 0.43)
        rx_b, rx_t = self.right_fit if self.right_fit else (w * 0.82, w * 0.57)

        # Tính độ lệch tâm làn (m) và độ cong tương đối
        lane_width_px = max(60.0, rx_b - lx_b)
        lane_center_bot = 0.5 * (lx_b + rx_b)
        lane_center_top = 0.5 * (lx_t + rx_t)
        offset_m = ((w * 0.5) - lane_center_bot) / lane_width_px * 3.5
        curve = (lane_center_top - lane_center_bot) / (w * 0.22)

        self.lane_offset_m = round(float(np.clip(offset_m, -1.5, 1.5)), 2)
        self.lane_curve = round(float(np.clip(curve, -1.2, 1.2)), 2)
        self.lanes_found = found
        return (int(lx_b), int(lx_t), int(rx_b), int(rx_t), y_top, y_bot)


class FSDManager:
    """
    Chạy song song YOLOv8n + MiDaS_v2 trên Orange Pi 6 CIX NPU + OpenCV Lane Keeping + Né xe tự động.
    """

    def __init__(
        self,
        cix_depth_path: str,
        cix_detect_path: str,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        input_size: int = 640,
        depth_size: int = 256,
        warn_dist_m: float = 13.0,
        danger_dist_m: float = 6.5,
    ):
        self.cix_depth_path = cix_depth_path
        self.cix_detect_path = cix_detect_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_size = input_size
        self.depth_size = depth_size

        self.warn_dist_m = float(warn_dist_m)
        self.danger_dist_m = float(danger_dist_m)
        self.scale_mode = "ROAD"

        self.lock = threading.Lock()
        self.det_post = YOLODetectPostprocessor(input_size=input_size)
        self.lane_tracker = LaneTracker()
        self.depth_engine = None
        self.det_engine = None
        self.active_providers = []

        self.load_ms = 0.0
        self.infer_ms = 0.0
        self.infer_history = deque(maxlen=40)

        self.latest_objects = []
        self.closest_vehicle = None
        self.alert_level = "SAFE"
        self.alert_msg = "BÁM LÀN TỰ ĐỘNG"
        self.maneuver = "LANE_KEEP"  # LANE_KEEP | AVOID_LEFT | AVOID_RIGHT | BRAKE
        self.target_shift_x = 0.0
        self.steer_deg = 0.0
        self.path_pts = []
        self.traffic_light = "GREEN"
        self._prev_closest_dist = None
        self._prev_t = time.time()
        self.closing_speed_mps = 0.0
        self.ttc_s = None
        self.blind_left = False
        self.blind_right = False
        self.dist_history = deque(maxlen=50)
        self.depth_profile = [0.0] * 20

        # Persistent 3D Vehicle Tracker (track_id, smooth x/z, vx/vz, yaw, direction)
        self._tracks = {}
        self._next_track_id = 1
        self._last_track_t = time.time()

        self._load_engines()

    def _load_engines(self):
        t0 = time.perf_counter()
        from ai.noe_wrapper import EngineInfer

        if os.path.exists(self.cix_depth_path) and os.path.exists(self.cix_detect_path):
            print("[FSD] Dang nap CIX NPU: MiDaS_v2 + YOLOv8n ...")
            self.depth_engine = EngineInfer(os.path.abspath(self.cix_depth_path))
            self.det_engine = EngineInfer(os.path.abspath(self.cix_detect_path), shared_npu=self.depth_engine.npu)
            self.active_providers = ["CIX NPU (YOLOv8n + MiDaS v2 + Lane)"]
        elif os.path.exists(self.cix_detect_path):
            self.det_engine = EngineInfer(os.path.abspath(self.cix_detect_path))
            self.active_providers = ["CIX NPU (YOLOv8n + Lane)"]
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        print(f"[FSD] Active: {self.active_providers} ({self.load_ms} ms)")

    def close(self):
        with self.lock:
            for attr in ("det_engine", "depth_engine"):
                eng = getattr(self, attr, None)
                if eng is not None and not eng._owns_context:
                    try:
                        eng.clean()
                    except Exception:
                        pass
                    setattr(self, attr, None)
            for attr in ("det_engine", "depth_engine"):
                eng = getattr(self, attr, None)
                if eng is not None:
                    try:
                        eng.clean()
                    except Exception:
                        pass
                    setattr(self, attr, None)

    def set_thresholds(self, warn_m: float, danger_m: float):
        self.danger_dist_m = max(0.3, min(20.0, float(danger_m)))
        self.warn_dist_m = max(self.danger_dist_m + 0.5, min(35.0, float(warn_m)))

    def set_scale_mode(self, mode: str):
        m = mode.upper()
        if m in ("ROAD", "INDOOR"):
            self.scale_mode = m
            if m == "INDOOR":
                self.warn_dist_m = 1.6
                self.danger_dist_m = 0.8
            else:
                self.warn_dist_m = 13.0
                self.danger_dist_m = 6.5

    def _estimate_distance_m(self, bw: float, orig_w: int, real_w_m: float, raw_depth: float) -> float:
        if self.scale_mode == "INDOOR":
            d_midas = 450.0 / max(raw_depth, 20.0)
            return float(np.clip(d_midas, 0.25, 6.0))

        focal_px = orig_w * 0.85
        d_geo = (real_w_m * focal_px) / max(bw, 8.0)
        if raw_depth > 1.0:
            d_midas = 3200.0 / max(raw_depth, 30.0)
            dist = 0.72 * d_geo + 0.28 * d_midas
        else:
            dist = d_geo
        return float(np.clip(dist, 2.0, 46.0))

    def _update_tracks(self, raw_objects: list, now: float) -> list:
        """Theo doi tung xe lien tuc theo ID, lam muot (x, z), tinh van toc (vx, vz) & huong di chuyen."""
        dt = float(np.clip(now - self._last_track_t, 0.03, 0.5))
        self._last_track_t = now

        used_tracks = set()
        tracked_out = []

        for o in raw_objects:
            best_tid = None
            best_d = 4.2
            for tid, tr in self._tracks.items():
                if tid in used_tracks or tr["type"] != o["type"]:
                    continue
                # Du doan vi tri hien tai cua track
                px = tr["x"] + tr["vx"] * dt
                pz = tr["z"] + tr["vz"] * dt
                d = float(np.hypot(px - o["x"], pz - o["z"]))
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid is None:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = {
                    "id": tid,
                    "type": o["type"],
                    "label": o["label"],
                    "x": o["x"],
                    "z": o["z"],
                    "vx": 0.0,
                    "vz": 0.0,
                    "yaw": 0.0,
                    "dir": "ONCOMING" if o["x"] < -6.2 else "SAME",
                    "missed": 0,
                }
            else:
                tid = best_tid
                tr = self._tracks[tid]
                old_x, old_z = tr["x"], tr["z"]
                # Lam muot vi tri (EMA) giam rung lac do bbox YOLO
                alpha_pos = 0.38
                nx = alpha_pos * o["x"] + (1.0 - alpha_pos) * old_x
                nz = alpha_pos * o["z"] + (1.0 - alpha_pos) * old_z
                inst_vx = float(np.clip((nx - old_x) / dt, -6.0, 6.0))
                inst_vz = float(np.clip((nz - old_z) / dt, -22.0, 14.0))
                tr["vx"] = 0.25 * inst_vx + 0.75 * tr["vx"]
                tr["vz"] = 0.25 * inst_vz + 0.75 * tr["vz"]
                tr["x"] = nx
                tr["z"] = nz
                tr["missed"] = 0

                # Xac dinh chieu di chuyen: nguoc chieu (lan ngoai cung trai hoac lao nhanh lai) vs cung chieu
                if nx < -6.2 or tr["vz"] < -11.5:
                    tr["dir"] = "ONCOMING"
                    tr["yaw"] = float(np.pi + np.clip(tr["vx"] * 0.06, -0.22, 0.22))
                else:
                    tr["dir"] = "SAME"
                    # Nghieng mui xe muot khi chuyen lan
                    tr["yaw"] = float(np.clip(-tr["vx"] * 0.09, -0.28, 0.28))

            used_tracks.add(tid)
            tr = self._tracks[tid]
            out_o = dict(o)
            out_o["id"] = tid
            out_o["x"] = round(tr["x"], 2)
            out_o["z"] = round(tr["z"], 2)
            out_o["dist_m"] = round(tr["z"], 2)
            out_o["vx"] = round(tr["vx"], 2)
            out_o["vz"] = round(tr["vz"], 2)
            out_o["yaw"] = round(tr["yaw"], 3)
            out_o["dir"] = tr["dir"]
            tracked_out.append(out_o)

        # Xoa cac track bien mat qua 4 frame
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in used_tracks:
                tr["missed"] += 1
                if tr["missed"] > 4:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        tracked_out.sort(key=lambda item: item["dist_m"])
        return tracked_out

    def _plan_avoidance(self, objects: list):
        """Lập kế hoạch né xe tự động + quỹ đạo đường cong mượt 3D."""
        vehicles = [o for o in objects if o["type"] in VEHICLE_TYPES]
        ego_lane_half = 1.6 if self.scale_mode == "INDOOR" else 2.05

        blocking = [v for v in vehicles if abs(v["x"]) <= ego_lane_half and v["dist_m"] <= self.warn_dist_m]
        left_busy = any(-5.5 <= v["x"] < -ego_lane_half and v["dist_m"] <= self.warn_dist_m * 1.3 for v in vehicles)
        right_busy = any(ego_lane_half < v["x"] <= 5.5 and v["dist_m"] <= self.warn_dist_m * 1.3 for v in vehicles)

        target_x = 0.0
        maneuver = "LANE_KEEP"
        if blocking:
            lead = blocking[0]
            if not left_busy:
                maneuver = "AVOID_LEFT"
                target_x = -3.4
            elif not right_busy:
                maneuver = "AVOID_RIGHT"
                target_x = 3.4
            else:
                maneuver = "BRAKE"
                target_x = 0.0
            steer = float(np.clip(target_x * 4.2, -18.0, 18.0))
        else:
            # Bám tâm làn đường
            steer = float(np.clip(-self.lane_tracker.lane_offset_m * 9.0 + self.lane_tracker.lane_curve * 6.0, -14.0, 14.0))

        # Làm mượt quỹ đạo né xe (EMA)
        self.target_shift_x = round(0.28 * target_x + 0.72 * self.target_shift_x, 2)
        self.steer_deg = round(0.30 * steer + 0.70 * self.steer_deg, 1)
        self.maneuver = maneuver

        # Tạo 14 điểm quỹ đạo S-curve từ z=2m đến z=24m
        pts = []
        curve = self.lane_tracker.lane_curve
        for i in range(14):
            t = i / 13.0
            z = 2.0 + t * 22.0
            # Hàm smoothstep S-curve: 3t^2 - 2t^3
            s = t * t * (3.0 - 2.0 * t)
            x = self.target_shift_x * s + curve * (t * t) * 2.2
            pts.append([round(x, 2), round(z, 2)])
        self.path_pts = pts
        return blocking

    def _draw_pip_overlay(self, img, lane_coords, objects, alert_level):
        lx_b, lx_t, rx_b, rx_t, y_top, y_bot = lane_coords
        overlay = img.copy()
        pts = np.array([
            [lx_b, y_bot], [lx_t, y_top], [rx_t, y_top], [rx_b, y_bot]
        ], dtype=np.int32)

        if alert_level == "DANGER":
            fill_col = (40, 45, 225)
        elif self.maneuver in ("AVOID_LEFT", "AVOID_RIGHT"):
            fill_col = (230, 160, 30)
        else:
            fill_col = (55, 185, 75)

        cv2.fillPoly(overlay, [pts], fill_col)
        cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)

        # Vạch làn trái (vàng) & phải (trắng/xanh)
        cv2.line(img, (lx_b, y_bot), (lx_t, y_top), (0, 225, 255), 3, cv2.LINE_AA)
        cv2.line(img, (rx_b, y_bot), (rx_t, y_top), (110, 255, 130), 3, cv2.LINE_AA)

        # Vẽ đường tâm bám làn / mũi tên né xe
        cx_b = (lx_b + rx_b) // 2
        cx_t = (lx_t + rx_t) // 2 + int(self.target_shift_x * 14)
        cv2.arrowedLine(img, (cx_b, y_bot - 6), (cx_t, y_top + 14), (255, 220, 80), 2, cv2.LINE_AA, tipLength=0.22)

        for o in objects:
            x1, y1, x2, y2 = o["box"]
            col = (50, 60, 255) if o["status"] == "DANGER" else ((0, 190, 255) if o["status"] == "WARN" else (80, 230, 110))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            txt = f"{o['label']} {o['dist_m']:.1f}m"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), col, -1)
            cv2.putText(img, txt, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

    def process_frame(self, frame):
        orig_h, orig_w = frame.shape[:2]
        depth_map = None
        dets = []

        # Phát hiện làn đường thực tế
        lane_coords = self.lane_tracker.detect(frame)

        with self.lock:
            infer_val = 0.0
            if self.depth_engine is not None:
                blob_d = preprocess_midas(frame, self.depth_size)
                raw_d = self.depth_engine.forward([blob_d])[0]
                depth_map = np.reshape(raw_d, (self.depth_size, self.depth_size)).astype(np.float32)
                infer_val += self.depth_engine._dur_time * 1000.0
            if self.det_engine is not None:
                blob_det = preprocess_resize_bgr(frame, self.input_size)
                raw_det = self.det_engine.forward(blob_det)[0]
                dets = self.det_post.decode_noe(raw_det, orig_w, orig_h, self.conf_thres, self.iou_thres)
                infer_val += self.det_engine._dur_time * 1000.0
            self.infer_ms = round(infer_val, 1)
            self.infer_history.append(infer_val)

        # Mini Depth V2 + horizon profile
        if depth_map is not None:
            lo = float(np.percentile(depth_map, 2))
            hi = float(np.percentile(depth_map, 98))
            norm = np.clip((depth_map - lo) / (hi - lo + 1e-6), 0.0, 1.0)
            depth_small = cv2.resize((norm * 255.0).astype(np.uint8), (240, 135), interpolation=cv2.INTER_LINEAR)
            depth_vis = cv2.applyColorMap(depth_small, cv2.COLORMAP_INFERNO)
            # 20 cột depth dọc đường chân trời cho Occupancy 3D
            band = norm[int(self.depth_size * 0.42):int(self.depth_size * 0.72), :]
            cols = np.array_split(band, 20, axis=1)
            self.depth_profile = [round(float(np.percentile(c, 85)), 3) for c in cols]
        else:
            depth_vis = np.zeros((135, 240, 3), dtype=np.uint8)

        objects = []
        dh, dw = depth_map.shape if depth_map is not None else (0, 0)
        has_tl = False

        for idx, (x1, y1, x2, y2, conf, cls_id) in enumerate(dets):
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            if label not in ROAD_CLASSES:
                continue
            obj_type, real_w_m = ROAD_CLASSES[label]
            if obj_type == "light":
                has_tl = True

            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            raw_d_val = 0.0
            if depth_map is not None:
                cx1 = int(np.clip((x1 + bw * 0.25) / orig_w * dw, 0, dw - 1))
                cx2 = int(np.clip((x2 - bw * 0.25) / orig_w * dw, cx1 + 1, dw))
                cy1 = int(np.clip((y1 + bh * 0.25) / orig_h * dh, 0, dh - 1))
                cy2 = int(np.clip((y2 - bh * 0.25) / orig_h * dh, cy1 + 1, dh))
                raw_d_val = float(np.median(depth_map[cy1:cy2, cx1:cx2]))

            dist_m = self._estimate_distance_m(bw, orig_w, real_w_m, raw_d_val)
            cx_norm = ((x1 + x2) * 0.5) / orig_w - 0.5
            lat_scale = 3.0 if self.scale_mode == "INDOOR" else 1.25
            x_m = float(np.clip(cx_norm * dist_m * lat_scale, -9.5, 9.5))

            is_vehicle = obj_type in VEHICLE_TYPES
            if is_vehicle and dist_m <= self.danger_dist_m:
                status = "DANGER"
            elif is_vehicle and dist_m <= self.warn_dist_m:
                status = "WARN"
            else:
                status = "SAFE"

            objects.append({
                "id": idx,
                "label": label,
                "type": obj_type,
                "conf": round(conf * 100.0, 1),
                "x": round(x_m, 2),
                "z": round(dist_m, 2),
                "dist_m": round(dist_m, 2),
                "status": status,
                "box": [int(x1), int(y1), int(x2), int(y2)],
            })

        now = time.time()
        objects = self._update_tracks(objects, now)
        blocking = self._plan_avoidance(objects)

        vehicles = [o for o in objects if o["type"] in VEHICLE_TYPES]
        closest = vehicles[0] if vehicles else None
        dt = max(0.05, now - self._prev_t)
        if closest is not None:
            if self._prev_closest_dist is not None:
                v_close = (self._prev_closest_dist - closest["dist_m"]) / dt
                self.closing_speed_mps = round(0.35 * v_close + 0.65 * self.closing_speed_mps, 2)
            self._prev_closest_dist = closest["dist_m"]
            # Time-To-Collision (TTC) khi xe dang lao lai gan (> 0.8 m/s)
            if self.closing_speed_mps > 0.8:
                self.ttc_s = round(min(9.9, closest["dist_m"] / self.closing_speed_mps), 1)
            else:
                self.ttc_s = None
            self.dist_history.append(round(closest["dist_m"], 2))
        else:
            self._prev_closest_dist = None
            self.closing_speed_mps = 0.0
            self.ttc_s = None
            self.dist_history.append(None)
        self._prev_t = now

        # Canh bao diem mu 2 ben (Blind-Spot Warning)
        bsw_z = 2.2 if self.scale_mode == "INDOOR" else 9.0
        self.blind_left = any(-6.2 <= v["x"] <= -1.9 and v["dist_m"] <= bsw_z for v in vehicles)
        self.blind_right = any(1.9 <= v["x"] <= 6.2 and v["dist_m"] <= bsw_z for v in vehicles)

        ttc_danger = (self.ttc_s is not None and self.ttc_s <= 2.2)
        if self.maneuver == "BRAKE" or ttc_danger or (closest and closest["dist_m"] <= self.danger_dist_m and blocking):
            alert_level = "DANGER"
            if ttc_danger:
                alert_msg = f"VA CHẠM TRONG {self.ttc_s:.1f}s! PHANH GẤP!"
            else:
                alert_msg = f"PHANH / NÉ GẤP! {closest['label'].upper()} ({closest['dist_m']:.1f}m)" if closest else "NGUY HIỂM!"
        elif self.maneuver == "AVOID_LEFT":
            alert_level = "WARN"
            alert_msg = f"NÉ XE SANG TRÁI ⬅ ({blocking[0]['dist_m']:.1f}m)"
        elif self.maneuver == "AVOID_RIGHT":
            alert_level = "WARN"
            alert_msg = f"NÉ XE SANG PHẢI ➡ ({blocking[0]['dist_m']:.1f}m)"
        elif closest and closest["dist_m"] <= self.warn_dist_m:
            alert_level = "WARN"
            alert_msg = f"XE ĐẾN GẦN ({closest['dist_m']:.1f}m) • BÁM LÀN"
        else:
            alert_level = "SAFE"
            alert_msg = "BÁM LÀN TỰ ĐỘNG • FSD CRUISE"

        rgb_vis = frame.copy()
        self._draw_pip_overlay(rgb_vis, lane_coords, objects, alert_level)

        self.latest_objects = objects
        self.closest_vehicle = closest
        self.alert_level = alert_level
        self.alert_msg = alert_msg
        self.traffic_light = "RED" if alert_level == "DANGER" else ("YELLOW" if (has_tl or alert_level == "WARN") else "GREEN")
        return rgb_vis, depth_vis

    def get_telemetry(self) -> dict:
        hist = list(self.infer_history)
        avg_ms = round(sum(hist) / len(hist), 1) if hist else 0.0
        return {
            "providers": self.active_providers,
            "infer_ms": self.infer_ms,
            "infer_avg_ms": avg_ms,
            "scale_mode": self.scale_mode,
            "warn_dist_m": self.warn_dist_m,
            "danger_dist_m": self.danger_dist_m,
            "alert_level": self.alert_level,
            "alert_msg": self.alert_msg,
            "maneuver": self.maneuver,
            "target_shift_x": self.target_shift_x,
            "steer_deg": self.steer_deg,
            "lane_offset_m": self.lane_tracker.lane_offset_m,
            "lane_curve": self.lane_tracker.lane_curve,
            "lanes_found": self.lane_tracker.lanes_found,
            "path_pts": self.path_pts,
            "depth_profile": self.depth_profile,
            "closest_vehicle": self.closest_vehicle,
            "closing_speed_mps": self.closing_speed_mps,
            "ttc_s": self.ttc_s,
            "blind_left": self.blind_left,
            "blind_right": self.blind_right,
            "dist_history": list(self.dist_history),
            "traffic_light": self.traffic_light,
            "vehicle_count": sum(1 for o in self.latest_objects if o["type"] in VEHICLE_TYPES),
            "objects": self.latest_objects,
        }
