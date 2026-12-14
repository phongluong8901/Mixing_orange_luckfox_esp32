import cv2
import numpy as np

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


class YOLODetectPostprocessor:
    """Postprocessing and drawing for YOLOv8 Object Detection (NOE .cix & ONNX)."""

    def __init__(self, input_size: int = 640):
        self.input_size = input_size
        xs, ys, ss = [], [], []
        for stride in (8, 16, 32):
            g = input_size // stride
            gx, gy = np.meshgrid(np.arange(g, dtype=np.float32) + 0.5, np.arange(g, dtype=np.float32) + 0.5)
            xs.append(gx.ravel())
            ys.append(gy.ravel())
            ss.append(np.full(g * g, stride, dtype=np.float32))
        self._anchor_x = np.concatenate(xs)
        self._anchor_y = np.concatenate(ys)
        self._anchor_s = np.concatenate(ss)
        self._dfl_bins = np.arange(16, dtype=np.float32)

    def decode_noe(self, raw_pred, orig_w: int, orig_h: int, conf_thres: float, iou_thres: float):
        preds = np.reshape(raw_pred, (84, 8400)).T
        scores = np.max(preds[:, 4:], axis=1)
        mask = scores > conf_thres
        preds, scores = preds[mask], scores[mask]
        if len(preds) == 0:
            return []

        class_ids = np.argmax(preds[:, 4:], axis=1)
        boxes = preds[:, :4].copy()
        sx, sy = orig_w / self.input_size, orig_h / self.input_size
        boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * sx
        boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * sy
        boxes[:, 2] *= sx
        boxes[:, 3] *= sy
        return self._nms(boxes, scores, class_ids, orig_w, orig_h, conf_thres, iou_thres)

    def decode_onnx(self, outputs, scale: float, dw: int, dh: int, orig_w: int, orig_h: int, conf_thres: float, iou_thres: float):
        if len(outputs) == 2 and outputs[0].shape[1] == 64:
            raw_dfl = np.squeeze(outputs[0]).T
            raw_scores = np.squeeze(outputs[1]).T
            scores = np.max(raw_scores, axis=1)
            mask = scores > conf_thres
            if not np.any(mask):
                return []
            scores = scores[mask]
            class_ids = np.argmax(raw_scores[mask], axis=1)
            dfl = raw_dfl[mask].reshape(-1, 4, 16)
            dfl_exp = np.exp(dfl - np.max(dfl, axis=-1, keepdims=True))
            ltrb = (dfl_exp / np.sum(dfl_exp, axis=-1, keepdims=True)) @ self._dfl_bins
            ax, ay, st = self._anchor_x[mask], self._anchor_y[mask], self._anchor_s[mask]
            x1 = ((ax - ltrb[:, 0]) * st - dw) / scale
            y1 = ((ay - ltrb[:, 1]) * st - dh) / scale
            x2 = ((ax + ltrb[:, 2]) * st - dw) / scale
            y2 = ((ay + ltrb[:, 3]) * st - dh) / scale
            boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        else:
            preds = np.squeeze(outputs[0]).T
            scores = np.max(preds[:, 4:], axis=1)
            mask = scores > conf_thres
            preds, scores = preds[mask], scores[mask]
            if len(preds) == 0:
                return []
            class_ids = np.argmax(preds[:, 4:], axis=1)
            boxes = preds[:, :4].copy()
            boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - dw) / scale
            boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - dh) / scale
            boxes[:, 2] /= scale
            boxes[:, 3] /= scale
        return self._nms(boxes, scores, class_ids, orig_w, orig_h, conf_thres, iou_thres)

    @staticmethod
    def _nms(boxes, scores, class_ids, orig_w, orig_h, conf_thres, iou_thres):
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_thres, iou_thres)
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                results.append((
                    max(0, int(x)),
                    max(0, int(y)),
                    min(orig_w, int(x + w)),
                    min(orig_h, int(y + h)),
                    float(scores[i]),
                    int(class_ids[i]),
                ))
        return results

    @staticmethod
    def draw(frame, detections) -> list:
        summary = []
        for x1, y1, x2, y2, conf, cls_id in detections:
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            summary.append({"label": label, "conf": round(conf * 100.0, 1), "box": [x1, y1, x2, y2]})
            text = f"{label} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (59, 130, 246), 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (59, 130, 246), -1)
            cv2.putText(frame, text, (x1 + 3, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return summary
