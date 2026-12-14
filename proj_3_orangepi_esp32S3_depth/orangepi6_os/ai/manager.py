import os
import time
import threading
from collections import deque

from ai.preprocess import preprocess_resize_bgr, preprocess_midas
from ai.yolo_detect import YOLODetectPostprocessor
from ai.depth_est import DepthEstimator, COLORMAP_MAP


class DepthAIManager:
    """Chuyên dụng cho bài toán Depth & Đo khoảng cách trên Orange Pi 6 CIX NPU."""

    SUPPORTED_MODES = ("DEPTH_OBJ", "DEPTH")
    SUPPORTED_VIEWS = ("SIDE_BY_SIDE", "DEPTH_PIP", "OVERLAY")
    SUPPORTED_COLORMAPS = tuple(COLORMAP_MAP.keys())

    def __init__(
        self,
        cix_depth_path: str,
        cix_detect_path: str,
        calib_file: str,
        conf_thres: float = 0.40,
        iou_thres: float = 0.45,
        input_size: int = 640,
        depth_size: int = 256,
        mode: str = "DEPTH_OBJ",
        view: str = "SIDE_BY_SIDE",
        colormap: str = "INFERNO",
        warn_cm: float = 60.0,
    ):
        self.cix_depth_path = cix_depth_path
        self.cix_detect_path = cix_detect_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_size = input_size
        self.depth_size = depth_size

        self.lock = threading.Lock()
        self.det_post = YOLODetectPostprocessor(input_size=input_size)
        self.depth_est = DepthEstimator(input_size=depth_size, calib_file=calib_file)

        self.mode = mode.upper()
        self.view = view.upper()
        self.colormap = colormap.upper()
        self.warn_cm = float(warn_cm)
        self.probe_nx = 0.5
        self.probe_ny = 0.5

        self.depth_engine = None
        self.det_engine = None
        self.active_providers = []
        self.model_name = ""
        self.model_size_mb = 0.0

        self.load_ms = 0.0
        self.pre_ms = 0.0
        self.infer_ms = 0.0
        self.post_ms = 0.0
        self.total_ai_ms = 0.0
        self.infer_history = deque(maxlen=60)

        self.latest_probe = {"nx": 0.5, "ny": 0.5, "raw": 0.0, "raw_instant": 0.0, "dist_cm": 0.0, "dist_m": 0.0}
        self.latest_zones = {}
        self.latest_objects = []

        self.load_mode(self.mode)

    def _release_engines(self):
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

    def close(self):
        with self.lock:
            self._release_engines()

    def load_mode(self, mode: str = "DEPTH_OBJ"):
        with self.lock:
            mode = mode.upper()
            if mode not in self.SUPPORTED_MODES:
                mode = "DEPTH"
            self._release_engines()

            t_load = time.perf_counter()
            from ai.noe_wrapper import EngineInfer

            if mode == "DEPTH_OBJ" and os.path.exists(self.cix_depth_path) and os.path.exists(self.cix_detect_path):
                print("[DepthAI] Dang nap NPU MiDaS_v2 + YOLOv8n...")
                self.depth_engine = EngineInfer(os.path.abspath(self.cix_depth_path))
                self.det_engine = EngineInfer(os.path.abspath(self.cix_detect_path), shared_npu=self.depth_engine.npu)
                self.model_name = "MiDaS_v2 + yolov8n (.cix)"
                self.model_size_mb = round(
                    (os.path.getsize(self.cix_depth_path) + os.path.getsize(self.cix_detect_path)) / (1024 * 1024), 2
                )
                self.active_providers = ["CIX NPU (MiDaS Depth + YOLO Distance)"]
            else:
                mode = "DEPTH"
                print("[DepthAI] Dang nap NPU MiDaS_v2...")
                self.depth_engine = EngineInfer(os.path.abspath(self.cix_depth_path))
                self.model_name = os.path.basename(self.cix_depth_path)
                self.model_size_mb = round(os.path.getsize(self.cix_depth_path) / (1024 * 1024), 2)
                self.active_providers = ["CIX NPU (MiDaS v2 Depth)"]

            self.load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
            self.mode = mode
            self.infer_history.clear()
            print(f"[DepthAI] Active: {self.active_providers} ({self.load_ms} ms)")

    def set_probe(self, nx: float, ny: float):
        self.probe_nx = max(0.02, min(0.98, float(nx)))
        self.probe_ny = max(0.02, min(0.98, float(ny)))
        self.depth_est._ema_probe_raw = None

    def set_view(self, view: str):
        v = view.upper()
        if v in self.SUPPORTED_VIEWS:
            self.view = v

    def set_colormap(self, cmap: str):
        c = cmap.upper()
        if c in self.SUPPORTED_COLORMAPS:
            self.colormap = c

    def set_warn_cm(self, cm: float):
        self.warn_cm = max(15.0, min(500.0, float(cm)))

    def set_conf(self, val: float):
        self.conf_thres = max(0.10, min(0.95, float(val)))

    def add_calib_point(self, dist_cm: float):
        raw_val = self.latest_probe.get("raw", 0.0)
        if raw_val <= 1e-6:
            raise ValueError("Chua nhan duoc frame depth tu camera de calib!")
        self.depth_est.calibrator.add_point(raw_val, dist_cm)
        return self.depth_est.calibrator.to_dict()

    def clear_calib(self):
        self.depth_est.calibrator.clear()
        return self.depth_est.calibrator.to_dict()

    def process_frame(self, frame):
        t_start = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]

        depth_raw_pred = None
        det_raw_pred = None

        with self.lock:
            if not self.depth_engine:
                return frame
            blob_depth = preprocess_midas(frame, self.depth_size)
            if self.mode == "DEPTH_OBJ" and self.det_engine:
                blob_det = preprocess_resize_bgr(frame, self.input_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                depth_raw_pred = self.depth_engine.forward([blob_depth])[0]
                det_raw_pred = self.det_engine.forward(blob_det)[0]
                infer_val = (self.depth_engine._dur_time + self.det_engine._dur_time) * 1000.0
            else:
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                depth_raw_pred = self.depth_engine.forward([blob_depth])[0]
                infer_val = self.depth_engine._dur_time * 1000.0

            self.infer_ms = round(infer_val, 1)
            self.infer_history.append(infer_val)

        t_post0 = time.perf_counter()
        depth_map = self.depth_est.decode_raw(depth_raw_pred)
        _, depth_color = self.depth_est.colorize(depth_map, orig_w, orig_h, self.colormap)

        probe = self.depth_est.sample_point(depth_map, self.probe_nx, self.probe_ny)
        zones = self.depth_est.compute_zones(depth_map, self.warn_cm)

        rgb_vis = frame.copy()
        objects = []
        if det_raw_pred is not None:
            dets = self.det_post.decode_noe(det_raw_pred, orig_w, orig_h, self.conf_thres, self.iou_thres)
            objects = self.depth_est.attach_object_distances(depth_map, dets, orig_w, orig_h, self.warn_cm)
            self.depth_est.draw_objects(rgb_vis, objects, self.warn_cm)

        out_frame = self.depth_est.compose(rgb_vis, depth_color, probe, self.warn_cm, self.view, self.colormap)

        self.latest_probe = probe
        self.latest_zones = zones
        self.latest_objects = objects
        self.post_ms = round((time.perf_counter() - t_post0) * 1000.0, 1)
        self.total_ai_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return out_frame

    def get_metrics(self) -> dict:
        hist = list(self.infer_history)
        avg_ms = round(sum(hist) / len(hist), 1) if hist else 0.0
        return {
            "mode": self.mode,
            "view": self.view,
            "colormap": self.colormap,
            "warn_cm": self.warn_cm,
            "conf_thres": round(self.conf_thres, 2),
            "providers": self.active_providers,
            "model_name": self.model_name,
            "model_size_mb": self.model_size_mb,
            "load_ms": self.load_ms,
            "pre_ms": self.pre_ms,
            "infer_ms": self.infer_ms,
            "infer_avg_ms": avg_ms,
            "post_ms": self.post_ms,
            "total_ai_ms": self.total_ai_ms,
            "probe": self.latest_probe,
            "zones": self.latest_zones,
            "objects": self.latest_objects,
            "calibration": self.depth_est.calibrator.to_dict(),
        }
