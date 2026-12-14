# --- orangepi
ping 192.168.1.11
ssh root@192.168.1.11

- scan
1..254 | ForEach-Object { $ip = "192.168.1.$_"; Start-Job -ScriptBlock { param($t) if (Test-Connection -ComputerName $t -Count 1 -Quiet -TimeoutSeconds 1) { $t } } -ArgumentList $ip } | Wait-Job | Receive-Job

- Hoặc xem nhanh bảng thiết bị đã nhận diện:
arp -a

# --- esp32s3
