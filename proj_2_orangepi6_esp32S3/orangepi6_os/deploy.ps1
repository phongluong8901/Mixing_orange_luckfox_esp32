param(
    [string]$HostName = "root@192.168.1.11",
    [string]$RemoteDir = "/root/opi6_vision/proj3_seg_depth",
    [string]$VenvPath = "/root/opi6_vision/proj2_npu_yolo/.venv",
    [switch]$Run
)

Write-Host "Dang dong bo Proj 3 (Seg + Depth 3D) sang $HostName`:$RemoteDir ..." -ForegroundColor Cyan

ssh $HostName "mkdir -p $RemoteDir"
$tmpTar = "$env:TEMP\proj3_deploy.tar.gz"
tar --exclude=".venv" --exclude="__pycache__" --exclude=".git" --exclude="deploy.ps1" --exclude="calib_imgs" --exclude="tools" --exclude="*.md" -czf $tmpTar .
if ($LASTEXITCODE -eq 0) {
    scp $tmpTar "${HostName}:${RemoteDir}/proj3_deploy.tar.gz"
}
if ($LASTEXITCODE -eq 0) {
    ssh $HostName "cd $RemoteDir && tar -xzf proj3_deploy.tar.gz && rm -f proj3_deploy.tar.gz"
}
$deployExit = $LASTEXITCODE
Remove-Item $tmpTar -ErrorAction SilentlyContinue

if ($deployExit -ne 0) {
    Write-Host "Deploy loi!" -ForegroundColor Red
    exit 1
}
Write-Host "Deploy thanh cong!" -ForegroundColor Green

if ($Run) {
    Write-Host "Dang khoi dong Proj 3 (NPU Seg + Depth 3D) tai http://192.168.1.11:8000 ..." -ForegroundColor Yellow
    ssh -t $HostName "cd $RemoteDir && export LD_LIBRARY_PATH=/usr/share/cix/lib:/usr/share/cix/lib/onnxruntime:`$LD_LIBRARY_PATH && export OPERATOR_PATH=/usr/share/cix/lib/onnxruntime/operator/ && export AIPULIB_PATH=/usr/share/cix/lib/onnxruntime && source $VenvPath/bin/activate && (python -c 'import libnoe' 2>/dev/null || `$HOME/.local/bin/uv pip install /usr/share/cix/pypi/libnoe-*.whl) && uvicorn app:app --host 0.0.0.0 --port 8000"
}
