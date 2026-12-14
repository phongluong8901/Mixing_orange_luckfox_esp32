# Lưu ý thực chiến khi làm Camera + AI NPU trên Orange Pi 6 (CIX P1)

Tài liệu tổng hợp các lỗi thực tế, bẫy hay gặp và cách xử lý khi phát triển các dự án Camera + NPU Zhouyi (28.8 TOPS) trên **Orange Pi 6 (Ubuntu 24.04 / Linux 6.6.89-cix)**.

---

## 1. Camera USB & V4L2 (`/dev/video*`)

- **Không mặc định là `/dev/video0`:** SoC CIX P1 có sẵn các thiết bị giải mã/mã hóa video phần cứng chiếm các index đầu, nên webcam USB thường nằm ở `/dev/video3` (hoặc cao hơn). Luôn kiểm tra trước bằng:
  ```bash
  v4l2-ctl --list-devices
  ```
- **Ép chuẩn `MJPG` qua `CAP_V4L2`:** Luôn mở camera với `cv2.VideoCapture(device_id, cv2.CAP_V4L2)` và set `MJPG` **trước** khi set độ phân giải và FPS. Nếu để mặc định (`YUYV`), băng thông USB sẽ kéo FPS tụt xuống chỉ còn 5–10 FPS ở 720p.
- **Đọc camera ở luồng (thread) riêng:** Tách vòng lặp `cap.read()` sang background thread, chỉ giữ frame mới nhất cho AI lấy ra xử lý. Nếu đọc trực tiếp trong vòng lặp AI/web stream sẽ bị dồn buffer V4L2 và trễ hình.
- **Hiểu đúng tải CPU khi chạy NPU:** Ngay cả khi YOLO đã chạy 100% trên NPU, CPU vẫn có thể ở mức **40%–50%**. Phần tải này chủ yếu do OpenCV giải mã MJPG 720p@30fps, resize/preprocess ảnh, vẽ bounding box và nén lại thành luồng JPEG MJPEG gửi qua Wi-Fi.

---

## 2. Môi trường Python & SDK NPU CIX (`onnxruntime_zhouyi`)

- **Bắt buộc Python 3.11 (`cp311`):** Ubuntu 24.04 mặc định cài Python 3.12, nhưng file wheel `onnxruntime_zhouyi-1.22.0-cp311-cp311-linux_aarch64.whl` trong `/usr/share/cix/pypi/` chỉ tương thích Python 3.11. Tạo môi trường ảo bằng `uv`:
  ```bash
  uv venv --python 3.11 .venv
  source .venv/bin/activate
  uv pip install /usr/share/cix/pypi/ZhouyiOperators_x2-*.whl
  uv pip install /usr/share/cix/pypi/onnxruntime_zhouyi-*.whl
  ```
- **Đăng ký thư viện `.so` của CIX vào hệ thống (làm 1 lần):**
  ```bash
  printf "/usr/share/cix/lib\n/usr/share/cix/lib/onnxruntime\n" | sudo tee /etc/ld.so.conf.d/cix.conf
  sudo ldconfig
  ```
- **Bắt buộc export biến môi trường trước khi chạy:** Nếu thiếu `OPERATOR_PATH`, runtime sẽ báo lỗi `Cannot find layerlib under path: ./operator:./:./lib` rồi crash:
  ```bash
  export LD_LIBRARY_PATH=/usr/share/cix/lib:/usr/share/cix/lib/onnxruntime:$LD_LIBRARY_PATH
  export AIPULIB_PATH=/usr/share/cix/lib/onnxruntime
  export OPERATOR_PATH=/usr/share/cix/lib/onnxruntime/operator/
  ```
- **Bắt buộc import `ZhouyiOperators` trong Python:** Trước khi gọi `ort.InferenceSession(...)`, phải import:
  ```python
  from ZhouyiOperators import operators  # noqa: F401
  ```
- **Tắt autosuspend của NPU nếu gặp lỗi treo:**
  ```bash
  echo "on" | sudo tee /sys/devices/platform/CIXH4000:00/power/control
  ```
- **Tham khảo mẫu chính chủ của hãng ngay trên board:**
  - Script mẫu: `/usr/share/cix/bin/npu/run_model.py` và `/usr/share/cix/bin/npu/README.md`
  - Model test mẫu: `/usr/share/cix/testdata/npu/onnxruntime/` (`mnist-12-int8`, `resnet50-v1-12-int8`)

---

## 3. Model ONNX & Lượng tử hóa INT8 (Phần "khó nhằn" nhất)

- **Không đưa thẳng `.onnx` FP32 vào `ZhouyiExecutionProvider`:** Các model FP32 xuất trực tiếp từ Ultralytics (như `yolov8n.onnx`) rất dễ làm bộ biên dịch JIT của `onnxruntime_zhouyi` bị lỗi bộ nhớ heap (`free(): invalid pointer` / `malloc_consolidate(): invalid chunk size`) và treo cứng tiến trình.
- **Dùng định dạng `QuantFormat.QOperator` (INT8):**
  - `onnxruntime_zhouyi` tương thích tốt nhất với **INT8 `QOperator`** (`QLinearConv`, `QLinearAdd`...), trùng định dạng với các model test `-12-int8` của CIX.
  - Tránh dùng `QuantFormat.QDQ` kèm `nodes_to_exclude` cắt giữa đồ thị vì bộ `IRChecker` của Zhouyi rất khắt khe và dễ báo lỗi `quantize_scale in DeQuantize is different with layer_top_scale before DeQuantize!`.
- **Bẫy chết người của YOLOv8 / YOLOv11 khi quantize INT8 (`Objects: 0`):**
  - Node cuối cùng `/model.22/Concat_3` ghép chung **tọa độ box `[0..640]`** với **xác suất class `[0..1]`** vào cùng 1 tensor `[1, 84, 8400]`.
  - Khi quantize chung sang `uint8` (`0..255`), bước nhảy là `640 / 255 ≈ 2.51` → **toàn bộ xác suất `< 1.0` bị làm tròn thành `0.0`**, dẫn tới NPU chạy rất nhanh nhưng không bao giờ vẽ bounding box.
  - **Cách xử lý triệt để:** Xóa node cuối `/model.22/Concat_3`, tách model thành **2 output độc lập** (`boxes [1, 4, 8400]` và `scores [1, 80, 8400]`) trước khi quantize toàn bộ sang `QOperator`. Khi đó `boxes` và `scores` có scale riêng, vừa qua `IRChecker` 100%, vừa giữ nguyên độ chính xác xác suất.
- **Bẫy Calibration (hiệu chuẩn INT8):**
  - **Tuyệt đối không** dùng ảnh nhiễu ngẫu nhiên (`np.random`) để calibrate. Trên ảnh nhiễu không có vật thể nên `MinMax` sẽ khóa trần xác suất `Sigmoid` ở `~0.06`, khiến mọi vật thể thật đều bị cắt dưới ngưỡng `0.45`.
  - **Phải dùng ảnh thật** (ảnh COCO hoặc tốt nhất là 20–50 ảnh chụp trực tiếp từ chính camera/góc quay của dự án) với đúng pipeline preprocess (`letterbox` + `RGB` + `/ 255.0`).
- **Luôn có fallback về CPU trong code:** Bọc `ort.InferenceSession` trong `try/except` để nếu NPU lỗi compile thì tự chuyển về `CPUExecutionProvider`, tránh chết luôn web server FastAPI.
- **Muốn ép tối đa hiệu năng gần 28.8 TOPS (3 core NPU):**
  - `onnxruntime_zhouyi` tiện để dựng nhanh nhưng vẫn compile JIT và một vài op (như `QLinearSoftmax`) có thể rơi về CPU.
  - Với sản phẩm thực tế cần độ trễ cực thấp (hoặc chạy song song nhiều model), nên dùng bộ **CIX AI Model Hub / `cixbuild`** biên dịch trước (AOT) thành file **`.cix`**, rồi chạy trực tiếp qua `libnoe` / `noe_engine` (wheel đã cài sẵn trong `/usr/share/cix/pypi/`).

---

## 4. Deploy & Debug từ Windows sang Orange Pi

- **Không dùng pipe nhị phân (`|`) trong Windows PowerShell 5.1:**
  - Lệnh `tar -cf - . | ssh ... "tar -xf -"` sẽ hỏng dữ liệu (`tar: Skipping to next header`) do PowerShell 5.1 tự chuyển luồng nhị phân qua text encoding.
  - **Cách chuẩn:** Nén ra file `.tar.gz` tạm → gửi bằng `scp` → `ssh` giải nén và xóa file tạm (hoặc chạy pipe qua `cmd /c`).
- **Cách thoát khi tiến trình NPU bị crash C++ / deadlock (không `Ctrl+C` được):**
  - Ngắt phiên SSH bị treo ngay trên PowerShell: bấm lần lượt **`Enter`** → **`~`** → **`.`**
  - Lấy lại dấu nhắc lệnh nếu đang ngồi trong SSH: bấm **`Ctrl + Z`** rồi chạy `kill -9 %1`
  - Ép diệt server bị treo trên Orange Pi:
    ```bash
    pkill -9 -f uvicorn
    ```
  - Khi test nạp model NPU mới qua terminal, luôn bọc bằng `timeout -k 2 20 python ...` để tự ngắt nếu treo quá 20 giây.


---

## 5. Hiểu đúng về 28.8 TOPS: Vì sao chạy NPU rồi mà CPU vẫn ~50% và Infer ~23 ms?

Câu trả lời ngắn gọn: **Đúng — hiện tại mới khai thác được một phần NPU, chưa chạm trần 28.8 TOPS** vì 2 nhóm lý do: **(A) Định dạng model/runtime** và **(B) Pipeline camera/web bằng CPU**.

### A. So sánh 2 cách chạy NPU trên Orange Pi 6

| Tiêu chí | Cách hiện tại: `.onnx` (INT8) + `onnxruntime_zhouyi` | Cách tối đa phần cứng: `.cix` (AOT) + `libnoe` / `noe_engine` |
|---|---|---|
| **Mức độ dễ làm** | Rất nhanh, xuất từ Ultralytics + quantize trên PC là chạy | Phức tạp hơn, cần bộ **CIX AI Model Hub / `cixbuild`** (Linux/Docker) |
| **Số core NPU dùng** | Chủ yếu chạy đơn luồng / bị chia nhỏ đồ thị | Biên dịch tối ưu cho **cả 3 core NPU** (khai thác sát 28.8 TOPS) |
| **Node không hỗ trợ** | Ví dụ `QLinearSoftmax` bị đẩy về `CPUExecutionProvider` → phải copy dữ liệu qua lại giữa NPU ↔ CPU mỗi frame | Tối ưu/gộp toán tử ngay lúc biên dịch trước, gần như không fallback CPU |
| **Tốc độ YOLOv8n (640×640)** | ~21–24 ms (~42 FPS lý thuyết) | ~3–6 ms (~150–300 FPS lý thuyết) |
| **Tải CPU** | ~45–55% (vì CPU gánh node fallback + OpenCV) | ~10–20% (CPU chỉ còn đọc camera + vẽ box + stream web) |

### B. Các bẫy gây tốn CPU oan trong code Camera + Web

1. **Chạy AI lặp lại trên cùng 1 frame cũ (`Stream AI FPS > Cam FPS`):**
   - Webcam trong phòng thiếu sáng thường tự hạ tốc độ xuống **15–20 FPS** (do auto-exposure).
   - Nếu vòng lặp web cứ lấy `cam.get_frame()` liên tục ở **30 FPS** mà không kiểm tra `frame_id` mới, hệ thống sẽ đem **cùng 1 bức ảnh cũ** chạy lại YOLO + nén JPEG gấp đôi số lần cần thiết (lãng phí ~40–50% CPU & NPU vô ích).
2. **Mở nhiều tab trình duyệt cùng xem `/video_feed`:**
   - Nếu gọi `detector.detect_and_draw()` trực tiếp bên trong `mjpeg_generator()`, mở 2 tab web = chạy 2 luồng YOLO song song → nhân đôi tải CPU/NPU.
   - **Cách chuẩn cho sản phẩm:** Chạy 1 thread AI duy nhất tạo ra `latest_jpeg`, còn `/video_feed` chỉ việc phát lại `latest_jpeg` đó cho mọi tab.
3. **Chi phí cố định của OpenCV 720p trên CPU:**
   - Giải mã MJPG 1280×720 + resize/letterbox + vẽ box + nén lại JPEG 80% (`~6–7 ms/frame` ở 30 FPS) luôn tiêu tốn khoảng 15–25% tổng CPU ngay cả khi NPU chạy siêu nhanh.
   - Muốn nhẹ hơn nữa có thể giảm độ phân giải stream xuống `640×480` hoặc dùng encoder phần cứng V4L2/H.264 (WebRTC/RTSP) thay cho MJPEG.


---

## 6. Kinh nghiệm thực chiến với `libnoe` (`.cix`) & Chọn model cho Real-time Camera

### A. Các quy tắc sống còn khi dùng `.cix` + `libnoe`
1. **KHÔNG nạp chung `libnoe` và `onnxruntime_zhouyi` trong cùng 1 tiến trình Python:**
   - Hai thư viện dùng 2 driver userspace AIPU khác nhau (`/usr/share/cix/lib/libaipudrv.so` vs `/usr/share/cix/lib/onnxruntime/libaipu_driver.so`).
   - Nếu `import onnxruntime` + `ZhouyiOperators` trước khi gọi `libnoe`, `noe_load_graph()` sẽ lỗi `[UMD ERR] helper.cpp:52: create bin file failed: ! (errno = 2)`.
   - **Cách đúng:** Dùng `libnoe` cho mọi model NPU `.cix`, và chỉ lazy-import `onnxruntime` (với `CPUExecutionProvider`, **không** import `ZhouyiOperators`) khi cần so sánh với CPU.
2. **Truyền đường dẫn tuyệt đối cho `EngineInfer`:** Luôn dùng `os.path.abspath(model_path)` khi gọi `noe_load_graph`.
3. **Chạy nhiều model `.cix` song song trên NPU:** Dùng chung **1 `NPU()` context** (`noe_init_context()` 1 lần duy nhất, truyền `shared_npu` cho các graph sau). Khi dọn dẹp, `clean()` các graph phụ trước rồi mới `noe_deinit_context()`.
4. **Tối ưu wrapper Python (`noe_wrapper.py`):** Code mẫu của CIX dùng `input_data.astype(float)` (`float64` tốn gấp đôi RAM/băng thông trên ARM) và gọi `.tobytes()` 2 lần. Đổi sang `np.float32` và chỉ gọi `.tobytes()` 1 lần giúp giảm đáng kể độ trễ CPU.

### B. Bảng benchmark thực tế trên Orange Pi 6 (CIX P1) — Chọn model nào cho mượt?

| Model (`.cix`) | Dung lượng | Kiến trúc | Thời gian Infer NPU | Max FPS | Đánh giá cho Camera Real-time |
|---|---:|---|---:|---:|---|
| `yolov8n.cix` (Detect) | 4.46 MB | CNN Nano | **~15.7 ms** | **~64 FPS** | Rất mượt, CPU ~11% |
| `yolov8s-pose.cix` (17 khớp) | 12.8 MB | CNN Small | **~18 ms** | **~55 FPS** | Chạy chung với `yolov8n` vẫn ~30 FPS |
| `pphuanseg.cix` (Tách nền người) | 2.86 MB | CNN siêu nhẹ | Nhẹ (real-time) | Cao | Phù hợp xóa phông / tách người 15–30 FPS |
| `MiDaS_v2.cix` (Depth 3D) | 17.91 MB | CNN Depth | Nhẹ hơn ViT nhiều | Trung–Cao | Phù hợp đo độ sâu 3D real-time |
| `depth_anything_v2.cix` | 33.49 MB | **ViT `518×518`** | **274 ms** | **3.6 FPS** | Đẹp nhưng chậm (chỉ hợp chụp từng ảnh) |
| `yolov8l_seg.cix` | 55.41 MB | **YOLO Large** | **471 ms** | **2.1 FPS** | Quá nặng cho real-time webcam |

> **Nguyên tắc chọn model NPU edge:** Ưu tiên **CNN bản `n` / `s`** (`< 20 MB`) thay vì bản `Large` (`> 50 MB`) hoặc **Vision Transformer (`ViT`)** nếu mục tiêu là stream camera mượt `15–30 FPS`.
