# --- 

# --- orangepi
ping 192.168.1.11
ssh root@192.168.1.11

- scan
1..254 | ForEach-Object { $ip = "192.168.1.$_"; Start-Job -ScriptBlock { param($t) if (Test-Connection -ComputerName $t -Count 1 -Quiet -TimeoutSeconds 1) { $t } } -ArgumentList $ip } | Wait-Job | Receive-Job

- Hoặc xem nhanh bảng thiết bị đã nhận diện:
arp -a

- 
shutdown -h now

--- run
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_2_orangepi6_esp32S3\orangepi6_os
.\deploy.ps1 -Run

# --- esp32s3 camera
- run tren platform io

# --- run
1. Trên PowerShell (.ps1):

powershell
cd d:\A_HackerBasic\All_projects\Embbeded\Mixing\proj_3_orangepi_esp32S3_depth\orangepi6_os
# Chạy 1 lần duy nhất để cài SSH key (nhập pass Orange Pi 1 lần này là xong mãi mãi)
.\deploy.ps1 -SetupKey
# Từ lần sau chạy deploy + start app KHÔNG hỏi mật khẩu nữa:
.\deploy.ps1 -Run

2. Trên Git Bash / WSL (.sh):

bash
cd /d/A_HackerBasic/All_projects/Embbeded/Mixing/proj_3_orangepi_esp32S3_depth/orangepi6_os
# Cài SSH key 1 lần duy nhất
./deploy.sh --setup-key
# Deploy + chạy app không cần nhập pass
./deploy.sh --run

# --- 
Mở Dashboard NPU Orange Pi 6: http://192.168.1.11:8000