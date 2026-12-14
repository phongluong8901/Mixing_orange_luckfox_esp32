param(
    [string]$HostName = "root@192.168.1.11",
    [string]$RemoteDir = "/root/opi6_vision/proj3_depth_esp32",
    [string]$VenvPath = "/root/opi6_vision/proj2_npu_yolo/.venv",
    [switch]$Run,
    [switch]$SetupKey
)

if ($SetupKey) {
    $keyPath = "$env:USERPROFILE\.ssh\id_ed25519"
    if (!(Test-Path $keyPath)) {
        Write-Host "Dang tao SSH key moi tai $keyPath ..." -ForegroundColor Cyan
        ssh-keygen -t ed25519 -N '""' -f $keyPath
    }
    Write-Host "Dang cai SSH key len $HostName (chi can nhap mat khau 1 lan nay thoi)..." -ForegroundColor Yellow
    Get-Content "$keyPath.pub" -Raw | ssh $HostName "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Cai SSH key thanh cong! Tu gio deploy se KHONG hoi mat khau nua." -ForegroundColor Green
    } else {
        Write-Host "Cai SSH key that bai!" -ForegroundColor Red
        exit 1
    }
    if (!$Run) { exit 0 }
}

Write-Host "Dang dong bo Proj 3 (Depth) sang $HostName`:$RemoteDir ..." -ForegroundColor Cyan
$cmdLine = "tar --exclude=.venv --exclude=__pycache__ --exclude=.git --exclude=deploy.ps1 --exclude=*.md --exclude=depth_calib.json -czf - . | ssh $HostName `"mkdir -p $RemoteDir && tar -xzf - -C $RemoteDir`""
cmd /c $cmdLine

if ($LASTEXITCODE -ne 0) {
    Write-Host "Deploy loi!" -ForegroundColor Red
    exit 1
}
Write-Host "Deploy thanh cong!" -ForegroundColor Green

if ($Run) {
    Write-Host "Dang dung server cu (neu co) va khoi dong Proj 3 Depth Vision UI tai http://192.168.1.11:8000 ..." -ForegroundColor Yellow
    ssh -t $HostName "fuser -k 8000/tcp 9001/tcp 2>/dev/null || pkill -x uvicorn 2>/dev/null || true; sleep 1; cd $RemoteDir && export LD_LIBRARY_PATH=/usr/share/cix/lib:/usr/share/cix/lib/onnxruntime:`$LD_LIBRARY_PATH && export OPERATOR_PATH=/usr/share/cix/lib/onnxruntime/operator/ && export AIPULIB_PATH=/usr/share/cix/lib/onnxruntime && source $VenvPath/bin/activate && (python -c 'import libnoe' 2>/dev/null || `$HOME/.local/bin/uv pip install /usr/share/cix/pypi/libnoe-*.whl) && uvicorn app:app --host 0.0.0.0 --port 8000"
}
