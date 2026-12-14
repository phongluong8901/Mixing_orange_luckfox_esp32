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

# --- 
Mở Dashboard NPU Orange Pi 6: http://192.168.1.11:8000