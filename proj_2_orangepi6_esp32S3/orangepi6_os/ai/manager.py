import os
import time
import threading
from collections import deque

from ai.preprocess import preprocess_letterbox, preprocess_resize_bgr, preprocess_imagenet, preprocess_midas
from ai.yolo_detect import YOLODetectPostprocessor
from ai.yolo_pose import YOLOPosePostprocessor
from ai.human_seg import HumanSegPostprocessor
from ai.depth_est import DepthPostprocessor

_ort = None


def _get_ort():
    global _ort
    if _ort is None:
        import onnxruntime as ort
        _ort = ort
    return _ort


class AIManager:
    """Manages lightweight real-time NPU (.cix via libnoe) and CPU (.onnx) models."""

    SUPPORTED_MODES = ("SEG_DEPTH", "SEG", "DEPTH", "DUAL", "POSE", "NOE", "CPU")

    def __init__(
        self,
        onnx_detect_path: str,
        cix_detect_path: str,
        cix_pose_path: str,
        cix_seg_path: str,
        cix_depth_path: str,
        conf_thres: float = 0.40,
        iou_thres: float = 0.45,
        input_size: int = 640,
        seg_size: int = 192,
        depth_size: int = 256,
        mode: str = "SEG_DEPTH",
    ):
        self.onnx_detect_path = onnx_detect_path
        self.cix_detect_path = cix_detect_path
        self.cix_pose_path = cix_pose_path
        self.cix_seg_path = cix_seg_path
        self.cix_depth_path = cix_depth_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_size = input_size
        self.seg_size = seg_size
        self.depth_size = depth_size

        self.lock = threading.Lock()
        self.det_post = YOLODetectPostprocessor(input_size=input_size)
        self.pose_post = YOLOPosePostprocessor()
        self.seg_post = HumanSegPostprocessor(input_size=seg_size)
        self.depth_post = DepthPostprocessor(input_size=depth_size)

        self.mode = mode
        self.session = None
        self.det_engine = None
        self.pose_engine = None
        self.seg_engine = None
        self.depth_engine = None
        self.input_name = None
        self.input_shape = []
        self.active_providers = []
        self.model_name = ""
        self.model_size_mb = 0.0

        self.load_ms = 0.0
        self.pre_ms = 0.0
        self.infer_ms = 0.0
        self.post_ms = 0.0
        self.total_ai_ms = 0.0
        self.infer_history = deque(maxlen=60)
        self.det_count = 0
        self.detections_summary = []

        self.load_mode(mode)

    def _release_engines(self):
        attrs = ("depth_engine", "seg_engine", "pose_engine", "det_engine")
        for attr in attrs:
            eng = getattr(self, attr, None)
            if eng is not None and not eng._owns_context:
                try:
                    eng.clean()
                except Exception:
                    pass
                setattr(self, attr, None)
        for attr in attrs:
            eng = getattr(self, attr, None)
            if eng is not None:
                try:
                    eng.clean()
                except Exception:
                    pass
                setattr(self, attr, None)
        self.session = None

    def close(self):
        with self.lock:
            self._release_engines()

    def set_conf(self, val: float):
        self.conf_thres = max(0.05, min(0.95, float(val)))

    def load_mode(self, mode: str = "SEG_DEPTH"):
        with self.lock:
            mode = mode.upper()
            self._release_engines()

            if mode in ("SEG_DEPTH", "SEG", "DEPTH", "DUAL", "POSE", "NOE"):
                t_load = time.perf_counter()
                try:
                    from ai.noe_wrapper import EngineInfer

                    if mode == "SEG_DEPTH" and os.path.exists(self.cix_seg_path) and os.path.exists(self.cix_depth_path):
                        print("[AI] Dang nap NPU HumanSeg + MiDaS Depth (pphuanseg.cix + MiDaS_v2.cix)...")
                        self.seg_engine = EngineInfer(os.path.abspath(self.cix_seg_path))
                        self.depth_engine = EngineInfer(os.path.abspath(self.cix_depth_path), shared_npu=self.seg_engine.npu)
                        self.model_name = "pphuanseg + MiDaS_v2 (.cix)"
                        self.model_size_mb = round(
                            (os.path.getsize(self.cix_seg_path) + os.path.getsize(self.cix_depth_path)) / (1024 * 1024), 2
                        )
                        self.input_shape = [1, 3, self.depth_size, self.depth_size]
                        self.active_providers = ["CIX_NOE Dual-AI NPU (HumanSeg + MiDaS 3D)"]
                    elif mode == "SEG" and os.path.exists(self.cix_seg_path):
                        print("[AI] Dang nap NPU HumanSeg (pphuanseg.cix)...")
                        self.seg_engine = EngineInfer(os.path.abspath(self.cix_seg_path))
                        self.model_name = os.path.basename(self.cix_seg_path)
                        self.model_size_mb = round(os.path.getsize(self.cix_seg_path) / (1024 * 1024), 2)
                        self.input_shape = [1, 3, self.seg_size, self.seg_size]
                        self.active_providers = ["CIX_NOE NPU (PP-HumanSeg Bokeh)"]
                    elif mode == "DEPTH" and os.path.exists(self.cix_depth_path):
                        print("[AI] Dang nap NPU MiDaS v2 Depth (MiDaS_v2.cix)...")
                        self.depth_engine = EngineInfer(os.path.abspath(self.cix_depth_path))
                        self.model_name = os.path.basename(self.cix_depth_path)
                        self.model_size_mb = round(os.path.getsize(self.cix_depth_path) / (1024 * 1024), 2)
                        self.input_shape = [1, 3, self.depth_size, self.depth_size]
                        self.active_providers = ["CIX_NOE NPU (MiDaS v2 3D Depth)"]
                    elif mode == "DUAL" and os.path.exists(self.cix_detect_path) and os.path.exists(self.cix_pose_path):
                        print("[AI] Dang nap Dual AI NPU (yolov8n.cix + yolov8s-pose.cix)...")
                        self.det_engine = EngineInfer(os.path.abspath(self.cix_detect_path))
                        self.pose_engine = EngineInfer(os.path.abspath(self.cix_pose_path), shared_npu=self.det_engine.npu)
                        self.model_name = "yolov8n + yolov8s-pose (.cix)"
                        self.model_size_mb = round(
                            (os.path.getsize(self.cix_detect_path) + os.path.getsize(self.cix_pose_path)) / (1024 * 1024), 2
                        )
                        self.input_shape = [1, 3, self.input_size, self.input_size]
                        self.active_providers = ["CIX_NOE Dual-AI NPU (Detect + Pose)"]
                    elif mode == "POSE" and os.path.exists(self.cix_pose_path):
                        print("[AI] Dang nap NPU Pose (yolov8s-pose.cix)...")
                        self.pose_engine = EngineInfer(os.path.abspath(self.cix_pose_path))
                        self.model_name = os.path.basename(self.cix_pose_path)
                        self.model_size_mb = round(os.path.getsize(self.cix_pose_path) / (1024 * 1024), 2)
                        self.input_shape = [1, 3, self.input_size, self.input_size]
                        self.active_providers = ["CIX_NOE NPU (Pose 17-Keypoints)"]
                    elif os.path.exists(self.cix_detect_path):
                        mode = "NOE"
                        print("[AI] Dang nap NPU Detect (yolov8n.cix)...")
                        self.det_engine = EngineInfer(os.path.abspath(self.cix_detect_path))
                        self.model_name = os.path.basename(self.cix_detect_path)
                        self.model_size_mb = round(os.path.getsize(self.cix_detect_path) / (1024 * 1024), 2)
                        self.input_shape = [1, 3, self.input_size, self.input_size]
                        self.active_providers = ["CIX_NOE NPU (Detect)"]
                    else:
                        raise FileNotFoundError("Khong tim thay file .cix")

                    self.load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
                    self.mode = mode
                    self.infer_history.clear()
                    print(f"[AI] Active: {self.active_providers} ({self.load_ms} ms)")
                    return
                except Exception as e:
                    print(f"[AI] NOE libnoe loi ({e}), chuyen ve CPU...")
                    self._release_engines()
                    mode = "CPU"

            ort = _get_ort()
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            print(f"[AI] Dang nap ONNX CPU ({self.onnx_detect_path})...")
            t_load = time.perf_counter()
            self.session = ort.InferenceSession(
                self.onnx_detect_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
            )
            self.load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
            inp0 = self.session.get_inputs()[0]
            self.input_name = inp0.name
            self.input_shape = list(inp0.shape)
            self.model_name = os.path.basename(self.onnx_detect_path)
            self.model_size_mb = round(os.path.getsize(self.onnx_detect_path) / (1024 * 1024), 2)
            self.active_providers = self.session.get_providers()
            self.mode = "CPU"
            self.infer_history.clear()
            print(f"[AI] Active providers: {self.active_providers} ({self.load_ms} ms)")

    def process_frame(self, frame):
        t_start = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]

        det_raw = None
        pose_raw = None
        seg_raw = None
        depth_raw = None
        onnx_outs = None
        scale = dw = dh = 0

        with self.lock:
            mode = self.mode
            if mode == "SEG_DEPTH" and self.seg_engine and self.depth_engine:
                blob_seg = preprocess_imagenet(frame, self.seg_size)
                blob_depth = preprocess_midas(frame, self.depth_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                seg_raw = self.seg_engine.forward([blob_seg])[0]
                depth_raw = self.depth_engine.forward([blob_depth])[0]
                infer_val = (self.seg_engine._dur_time + self.depth_engine._dur_time) * 1000.0
            elif mode == "SEG" and self.seg_engine:
                blob_seg = preprocess_imagenet(frame, self.seg_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                seg_raw = self.seg_engine.forward([blob_seg])[0]
                infer_val = self.seg_engine._dur_time * 1000.0
            elif mode == "DEPTH" and self.depth_engine:
                blob_depth = preprocess_midas(frame, self.depth_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                depth_raw = self.depth_engine.forward([blob_depth])[0]
                infer_val = self.depth_engine._dur_time * 1000.0
            elif mode == "DUAL" and self.det_engine and self.pose_engine:
                blob_det = preprocess_resize_bgr(frame, self.input_size)
                blob_pose, scale, dw, dh = preprocess_letterbox(frame, self.input_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                det_raw = self.det_engine.forward(blob_det)[0]
                pose_raw = self.pose_engine.forward(blob_pose)[0]
                infer_val = (self.det_engine._dur_time + self.pose_engine._dur_time) * 1000.0
            elif mode == "POSE" and self.pose_engine:
                blob_pose, scale, dw, dh = preprocess_letterbox(frame, self.input_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                pose_raw = self.pose_engine.forward(blob_pose)[0]
                infer_val = self.pose_engine._dur_time * 1000.0
            elif mode == "NOE" and self.det_engine:
                blob_det = preprocess_resize_bgr(frame, self.input_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                det_raw = self.det_engine.forward(blob_det)[0]
                infer_val = self.det_engine._dur_time * 1000.0
            elif self.session is not None:
                blob, scale, dw, dh = preprocess_letterbox(frame, self.input_size)
                self.pre_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                t0 = time.perf_counter()
                onnx_outs = self.session.run(None, {self.input_name: blob})
                infer_val = (time.perf_counter() - t0) * 1000.0
            else:
                return frame

            self.infer_ms = round(infer_val, 1)
            self.infer_history.append(infer_val)

        t_post0 = time.perf_counter()
        summary = []
        out_frame = frame

        if seg_raw is not None:
            mask_f = self.seg_post.decode_noe(seg_raw, orig_w, orig_h)
            out_frame, seg_sum = self.seg_post.draw(frame, mask_f, threshold=self.conf_thres)
            summary.extend(seg_sum)

        if det_raw is not None:
            dets = self.det_post.decode_noe(det_raw, orig_w, orig_h, self.conf_thres, self.iou_thres)
            summary.extend(self.det_post.draw(out_frame, dets))
        elif onnx_outs is not None:
            dets = self.det_post.decode_onnx(onnx_outs, scale, dw, dh, orig_w, orig_h, self.conf_thres, self.iou_thres)
            summary.extend(self.det_post.draw(out_frame, dets))

        if pose_raw is not None:
            poses = self.pose_post.decode_noe(pose_raw, scale, dw, dh, orig_w, orig_h, self.conf_thres, self.iou_thres)
            summary.extend(self.pose_post.draw(out_frame, poses, draw_box=(mode == "POSE")))

        if depth_raw is not None:
            _, depth_color = self.depth_post.decode_noe(depth_raw, orig_w, orig_h)
            if mode == "SEG_DEPTH":
                out_frame = self.depth_post.compose_side_by_side(out_frame, depth_color, left_title="HumanSeg Bokeh", right_title="MiDaS v2 Depth 3D")
            else:
                out_frame = self.depth_post.compose_depth_with_pip(frame, depth_color)
                summary.append({"label": "MiDaS 3D Depth", "conf": 100.0, "box": [0, 0, orig_w, orig_h]})

        self.det_count = len(summary)
        self.detections_summary = summary
        self.post_ms = round((time.perf_counter() - t_post0) * 1000.0, 1)
        self.total_ai_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return out_frame

    def get_metrics(self) -> dict:
        hist = list(self.infer_history)
        if hist:
            avg_ms = round(sum(hist) / len(hist), 1)
            min_ms = round(min(hist), 1)
            max_ms = round(max(hist), 1)
            theo_fps = round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0
        else:
            avg_ms = min_ms = max_ms = theo_fps = 0.0
        return {
            "mode": self.mode,
            "providers": self.active_providers,
            "model_name": self.model_name,
            "model_size_mb": self.model_size_mb,
            "input_shape": self.input_shape,
            "load_ms": self.load_ms,
            "conf_thres": round(self.conf_thres, 2),
            "pre_ms": self.pre_ms,
            "infer_ms": self.infer_ms,
            "infer_avg_ms": avg_ms,
            "infer_min_ms": min_ms,
            "infer_max_ms": max_ms,
            "post_ms": self.post_ms,
            "total_ai_ms": self.total_ai_ms,
            "theo_fps": theo_fps,
            "det_count": self.det_count,
            "detections": self.detections_summary,
        }
