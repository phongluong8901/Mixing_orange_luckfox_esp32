import cv2
import numpy as np
from ai.yolo_detect import COCO_CLASSES

# Distinct BGR palette for segmentation masks
SEG_PALETTE = [
    (246, 130, 59), (94, 197, 34), (68, 68, 239), (11, 158, 245),
    (247, 85, 168), (212, 182, 6), (22, 115, 249), (153, 72, 236),
    (166, 184, 20), (129, 185, 16), (241, 102, 99), (4, 138, 202),
]


class YOLOSegPostprocessor:
    """Postprocessing and mask rendering for YOLOv8 Instance Segmentation (yolov8l_seg.cix)."""

    def __init__(self, input_size: int = 640, mask_size: int = 160):
        self.input_size = input_size
        self.mask_size = mask_size
        self.mask_ratio = mask_size / input_size

    def decode_noe(self, raw_preds, scale: float, dw: int, dh: int, orig_w: int, orig_h: int, conf_thres: float, iou_thres: float):
        preds = np.reshape(raw_preds[0], (116, 8400)).T      # [8400, 116]
        protos = np.reshape(raw_preds[1], (32, self.mask_size, self.mask_size))  # [32, 160, 160]

        class_scores = preds[:, 4:84]
        scores = np.max(class_scores, axis=1)
        mask = scores > conf_thres
        if not np.any(mask):
            return []

        preds = preds[mask]
        scores = scores[mask]
        class_ids = np.argmax(class_scores[mask], axis=1)
        mask_coeffs = preds[:, 84:]  # [N, 32]

        boxes = preds[:, :4].copy()
        boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - dw) / scale
        boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - dh) / scale
        boxes[:, 2] /= scale
        boxes[:, 3] /= scale

        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_thres, iou_thres)
        if len(indices) == 0:
            return []

        keep = indices.flatten()
        # Decode masks ONLY for kept NMS instances -> fast on ARM CPU
        protos_flat = protos.reshape(32, -1)  # [32, 25600]
        raw_masks = mask_coeffs[keep] @ protos_flat  # [K, 25600]
        raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -20.0, 20.0)))
        raw_masks = raw_masks.reshape(-1, self.mask_size, self.mask_size)

        # Crop letterbox padding in 160x160 prototype space
        pad_x = int(round(dw * self.mask_ratio))
        pad_y = int(round(dh * self.mask_ratio))
        valid_w = max(1, self.mask_size - 2 * pad_x)
        valid_h = max(1, self.mask_size - 2 * pad_y)

        results = []
        for idx_k, i in enumerate(keep):
            x, y, w, h = boxes[i]
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(orig_w, int(x + w))
            y2 = min(orig_h, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue

            m_crop = raw_masks[idx_k, pad_y:pad_y + valid_h, pad_x:pad_x + valid_w]
            m_full = cv2.resize(m_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            # Restrict mask strictly inside object bounding box
            m_box = (m_full[y1:y2, x1:x2] > 0.5)
            results.append((x1, y1, x2, y2, float(scores[i]), int(class_ids[i]), m_box))
        return results

    @staticmethod
    def draw(frame, segments, depth_u8=None, alpha: float = 0.45) -> list:
        summary = []
        overlay = frame.copy()

        for x1, y1, x2, y2, conf, cls_id, m_box in segments:
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            color = SEG_PALETTE[cls_id % len(SEG_PALETTE)]

            # Paint translucent mask inside bbox
            roi = overlay[y1:y2, x1:x2]
            roi[m_box] = color

            # Optional proximity tag from depth map (brighter in Depth Anything V2 = closer)
            prox_tag = ""
            if depth_u8 is not None and np.any(m_box):
                d_roi = depth_u8[y1:y2, x1:x2]
                med_val = float(np.median(d_roi[m_box]))
                if med_val >= 170:
                    prox_tag = " • Near"
                elif med_val >= 95:
                    prox_tag = " • Mid"
                else:
                    prox_tag = " • Far"

            summary.append({
                "label": f"{label}{prox_tag}",
                "conf": round(conf * 100.0, 1),
                "box": [x1, y1, x2, y2],
            })

        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

        # Draw crisp contours & labels on top of blended mask
        for idx, (x1, y1, x2, y2, conf, cls_id, m_box) in enumerate(segments):
            color = SEG_PALETTE[cls_id % len(SEG_PALETTE)]
            contours, _ = cv2.findContours(m_box.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                shifted = [c + np.array([[[x1, y1]]], dtype=np.int32) for c in contours]
                cv2.drawContours(frame, shifted, -1, color, 2, cv2.LINE_AA)

            text = f"{summary[idx]['label']} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, text, (x1 + 3, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        return summary
