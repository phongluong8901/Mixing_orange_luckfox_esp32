# --- luckfox mic + speaker(8om 1w)
- Quét nhanh toàn bộ mạng 192.168.1.x và liệt kê thiết bị đang sống:

DOS
 
Chờ 3–5 giây rồi chạy tiếp:

DOS
arp -a | findstr "192.168.1." | findstr "dynamic"
Xác nhận: Hiện danh sách các IP 192.168.1.x đang hoạt động (loại trừ .1 là router và .8 là máy tính của bạn).

- 
Ping kiểm tra trực tiếp Luckfox (qua Wi-Fi hoặc USB RNDIS):

Qua Wi-Fi:

DOS
ping 192.168.1.3
Qua cáp USB (nếu đang cắm thẳng PC ở chế độ Peripheral):

DOS
ping 172.32.0.93

- 
SSH vào Luckfox:

Qua Wi-Fi (hoặc thay bằng IP mới tìm thấy ở bước 1):

DOS
ssh root@192.168.1.3
Qua cáp USB:

DOS
ssh root@172.32.0.93

- 
Quét toàn mạng tìm IP đang mở cổng SSH (port 22):
Mở PowerShell (không dùng CMD) và dán nguyên dòng này:

PowerShell
1..254 | ForEach-Object { $ip="192.168.1.$_"; $t=New-Object System.Net.Sockets.TcpClient; try { if ($t.ConnectAsync($ip,22).Wait(120)) { Write-Output "SSH OPEN: $ip" } } catch {} finally { $t.Close() } }
Xác nhận: Chờ khoảng 15–30 giây, nếu Luckfox đã nối Wi-Fi nó sẽ in ra dòng SSH OPEN: 192.168.1.X.

# --- esp32 s3 - camera ov3

# ---

- deploy luckfox
.\deploy.ps1 192.168.1.8

- nap firmware esp32s3
dung platformio

- 
Ngon lành rồi! Hai board đã thông nhau hoàn toàn (ESP32-S3 192.168.1.7 ➔ Luckfox NPU 192.168.1.8:9001).

Bạn mở trình duyệt vào 2 địa chỉ này:

Dashboard NPU 1 TOPS (xem camera + nhận diện & đăng ký khuôn mặt): http://192.168.1.8:8080

Trang trạng thái ESP32-S3 (xem FPS, sóng Wi-Fi, hoặc đổi IP Luckfox sau này): http://192.168.1.7/

# ---
Quét tìm đúng IP Wi-Fi của Luckfox trên PowerShell:
Mở PowerShell (không dùng CMD) và dán lệnh sau để lọc đúng máy đang mở cổng SSH (port 22):

PowerShell
1..254 | ForEach-Object { $ip="192.168.1.$_"; $t=New-Object System.Net.Sockets.TcpClient; try { if ($t.ConnectAsync($ip,22).Wait(120)) { Write-Output "SSH OPEN: $ip" } } catch {} finally { $t.Close() } }
Xác nhận: Chờ 15-30 giây, terminal sẽ in ra dòng SSH OPEN: 192.168.1.X (đó mới là IP thật của Luckfox).