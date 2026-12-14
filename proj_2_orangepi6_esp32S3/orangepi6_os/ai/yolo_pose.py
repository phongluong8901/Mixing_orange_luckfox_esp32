import cv2
import numpy as np

# 17 COCO keypoints skeleton connections (0-indexed)
POSE_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
    (5, 11), (6, 12), (11, 12),               # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # Legs
]


def classify_pose(kpts, kpt_thres: float = 0.35) -> str:
    """Classify basic human posture from COCO 17 keypoints [17, 3]."""
    l_sh, r_sh = kpts[5], kpts[6]
    l_wr, r_wr = kpts[9], kpts[10]
    l_up = l_wr[2] > kpt_thres and l_sh[2] > kpt_thres and l_wr[1] < l_sh[1] - 15
    r_up = r_wr[2] > kpt_thres and r_sh[2] > kpt_thres and r_wr[1] < r_sh[1] - 15
    if l_up and r_up:
        return "Hands Up"
    if l_up:
        return "Left Hand Up"
    if r_up:
        return "Right Hand Up"
    return "Pose"


class YOLOPosePostprocessor:
    """Postprocessing and skeleton drawing for YOLOv8-Pose (17 keypoints)."""

    @staticmethod
    def decode_noe(raw_pred, scale: float, dw: int, dh: int, orig_w: int, orig_h: int, conf_thres: float, iou_thres: float):
        preds = np.reshape(raw_pred, (56, 8400)).T  # [8400, 56]
        scores = preds[:, 4]
        mask = scores > conf_thres
        preds, scores = preds[mask], scores[mask]
        if len(preds) == 0:
            return []

        boxes = preds[:, :4].copy()
        boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - dw) / scale
        boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - dh) / scale
        boxes[:, 2] /= scale
        boxes[:, 3] /= scale

        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_thres, iou_thres)
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                kpts = preds[i, 5:].reshape(17, 3).copy()
                kpts[:, 0] = np.clip((kpts[:, 0] - dw) / scale, 0, orig_w)
                kpts[:, 1] = np.clip((kpts[:, 1] - dh) / scale, 0, orig_h)
                results.append((
                    max(0, int(x)),
                    max(0, int(y)),
                    min(orig_w, int(x + w)),
                    min(orig_h, int(y + h)),
                    float(scores[i]),
                    kpts,
                ))
        return results

    @staticmethod
    def draw(frame, poses, draw_box: bool = True, kpt_thres: float = 0.35) -> list:
        summary = []
        for x1, y1, x2, y2, conf, kpts in poses:
            action = classify_pose(kpts, kpt_thres=kpt_thres)
            summary.append({"label": action, "conf": round(conf * 100.0, 1), "box": [x1, y1, x2, y2]})

            for a, b in POSE_SKELETON:
                if kpts[a, 2] > kpt_thres and kpts[b, 2] > kpt_thres:
                    pt1 = (int(kpts[a, 0]), int(kpts[a, 1]))
                    pt2 = (int(kpts[b, 0]), int(kpts[b, 1]))
                    cv2.line(frame, pt1, pt2, (34, 197, 94), 2, cv2.LINE_AA)
            for idx in range(17):
                if kpts[idx, 2] > kpt_thres:
                    pt = (int(kpts[idx, 0]), int(kpts[idx, 1]))
                    color = (0, 215, 255) if idx <= 4 else (56, 189, 248)
                    cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)

            if draw_box:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (34, 197, 94), 2)

            tag = f"{action} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(th + 4, y1 - 4) if draw_box else max(th + 8, y1 + 24)
            cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), (22, 163, 74), -1)
            cv2.putText(frame, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return summary
