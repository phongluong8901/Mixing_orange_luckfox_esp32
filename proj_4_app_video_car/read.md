# Proj 4 — Tesla FSD 3D Car Vision (Orange Pi 6 NPU + ESP32-S3 / Video Dashcam)

## Deploy & Chạy trên Orange Pi 6
```powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_4_app_video_car\orangepi6_os
.\deploy.ps1 -Run
```

Mở trình duyệt: http://192.168.1.11:8000

## Tính năng chính
- **6 góc nhìn 3D** (phím `1`–`6`) + kéo chuột xoay 360° & cuộn zoom: `Chase`, `God's-Eye`, `Left 3/4`, `Right 3/4`, `Front Cam`, `Hood POV`.
- **Chế độ hiển thị**: `Reality View`, `Occupancy` (lưới 3D), `Night` (giao diện tối).
- **Cảnh báo xe đến gần (FCW)**: đổi màu xe 3D + vạch làn sang cam/đỏ, vòng radar nhấp nháy, banner cảnh báo và còi bíp tùy chọn.
- **3 nguồn đầu vào**:
  1. `ESP32 Cam`: nhận trực tiếp từ ESP32-S3 TCP `:9001`.
  2. `Video`: bấm **Tải Video Dashcam (.mp4)** ngay trên web để chạy thử qua NPU `YOLOv8n + MiDaS_v2`.
  3. `Mô phỏng`: test nhanh giao diện 3D + 6 góc nhìn + cảnh báo va chạm ngay cả khi chưa có xe thật.


# ---
Cách chạy (2 cửa sổ PowerShell)

Cửa sổ 1 — Deploy & chạy Orange Pi 6:

powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_4_app_video_car\orangepi6_os
.\deploy.ps1 -Run

Cửa sổ 2 — Stream file 412 MB từ PC sang Orange Pi 6:

powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_4_app_video_car
python .\stream_pc_video.py

(Nếu Windows Firewall hỏi quyền cho Python trên mạng Private thì bấm Allow nhé). Xong mở http://192.168.1.11:8000 trên PC hoặc iPad là thấy video 412 MB chạy trực tiếp qua NPU luôn!


# ---
ping orangepi6.local

ssh root@192.168.1.7

# ---
Đã đổi IP trong stream_pc_video.py sang 192.168.1.7 luôn rồi nhé!

Chạy 2 cửa sổ PowerShell:

Cửa sổ 1 (Orange Pi 6):
powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_4_app_video_car\orangepi6_os
.\deploy.ps1 -Run
Cửa sổ 2 (Stream video từ PC sang Orange Pi 6):
powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_4_app_video_car
python .\stream_pc_video.py

Rồi mở http://192.168.1.7:8000 trên PC hoặc iPad!