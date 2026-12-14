import argparse
import glob
import os
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


class YOLODataReader(CalibrationDataReader):
    def __init__(self, input_name: str, input_size: int = 640, calib_dir: str | None = None, num_samples: int = 20):
        self.input_name = input_name
        self.data = []

        if calib_dir and os.path.isdir(calib_dir):
            import cv2

            paths = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                paths.extend(glob.glob(os.path.join(calib_dir, ext)))
            imgs = []
            for p in paths:
                img = cv2.imread(p)
                if img is not None:
                    imgs.append(img)

            def preprocess(frame):
                h, w = frame.shape[:2]
                scale = min(input_size / w, input_size / h)
                nw, nh = int(w * scale), int(h * scale)
                resized = cv2.resize(frame, (nw, nh))
                canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
                dw, dh = (input_size - nw) // 2, (input_size - nh) // 2
                canvas[dh : dh + nh, dw : dw + nw] = resized
                blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                return np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

            # Generate diverse real-image augmentations (flip, brightness, scale)
            for img in imgs:
                variants = [
                    img,
                    cv2.flip(img, 1),
                    np.clip(img.astype(np.float32) * 0.7, 0, 255).astype(np.uint8),
                    np.clip(img.astype(np.float32) * 1.25, 0, 255).astype(np.uint8),
                    cv2.resize(img, (0, 0), fx=0.5, fy=0.5),
                ]
                for v in variants:
                    self.data.append({self.input_name: preprocess(v)})
                    if len(self.data) >= num_samples:
                        break
                if len(self.data) >= num_samples:
                    break

        if not self.data:
            raise RuntimeError("No calibration images found! Pass --calib-dir with real images.")

        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self.data)


def main():
    parser = argparse.ArgumentParser(description="Quantize YOLOv8n ONNX (FP32) to INT8 QDQ for Zhouyi NPU")
    parser.add_argument("--input", default="models/yolov8n.onnx", help="Input FP32 ONNX model")
    parser.add_argument("--output", default="models/yolov8n_int8.onnx", help="Output INT8 QDQ ONNX model")
    parser.add_argument("--calib-dir", default=None, help="Optional folder of calibration images")
    parser.add_argument("--samples", type=int, default=20, help="Number of calibration samples")
    args = parser.parse_args()

    prep_path = args.input.replace(".onnx", "_prep.onnx")
    split_path = args.input.replace(".onnx", "_split.onnx")
    print("[1/4] Cutting dfl/Softmax tail -> 2 outputs: dfl_raw [1,64,8400] & scores [1,80,8400] ...")
    raw_model = onnx.load(args.input)
    in_name = raw_model.graph.input[0].name
    onnx.utils.extract_model(
        args.input,
        split_path,
        input_names=[in_name],
        output_names=["/model.22/Concat_output_0", "/model.22/Sigmoid_output_0"],
    )

    print(f"[2/4] Pre-processing {split_path} -> {prep_path} ...")
    quant_pre_process(split_path, prep_path, skip_symbolic_shape=False)

    model = onnx.load(prep_path)
    input_name = model.graph.input[0].name
    print(f"[3/4] Quantizing full graph (QOperator INT8, input={input_name}) -> {args.output} ...")

    reader = YOLODataReader(input_name=input_name, input_size=640, calib_dir=args.calib_dir, num_samples=args.samples)
    quantize_static(
        model_input=prep_path,
        model_output=args.output,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        calibrate_method=CalibrationMethod.MinMax,
    )

    for tmp in (prep_path, split_path):
        if os.path.exists(tmp):
            os.remove(tmp)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"[4/4] Done! Saved {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
