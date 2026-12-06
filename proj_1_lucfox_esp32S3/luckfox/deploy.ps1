param(
  [string]$LuckfoxIP = "192.168.1.8",
  [string]$LuckfoxUser = "root"
)

$ErrorActionPreference = "Stop"
$RemoteDir = "/root/npu_rt"
$LogFile = "$RemoteDir/node.log"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

$TextFiles = @(
  "luckfox_vision_node.py",
  "ai_assistant.py",
  "gemini_live.py",
  "npu_worker.py",
  "face_db.py",
  "web_server.py",
  "index.html"
)

$LocalDetModel = Join-Path $ScriptDir "colab\RetinaFace.rknn"
$LocalRecModel = Join-Path $ScriptDir "colab\MobileFaceNet.rknn"
$LocalFaceBin  = Join-Path $ScriptDir "colab\rknn_face_daemon"
$LocalLegacyBin = Join-Path $ScriptDir "colab\rknn_retinaface_daemon"

foreach ($f in $TextFiles) {
  $p = Join-Path $ScriptDir $f
  if (-not (Test-Path $p)) {
    Write-Error "[X] Khong tim thay $p"
    exit 1
  }
}
if (-not (Test-Path $LocalDetModel)) {
  Write-Error "[X] Khong tim thay $LocalDetModel"
  exit 1
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("luckfox_deploy_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
  $ScpList = @()
  foreach ($f in $TextFiles) {
    $src = Join-Path $ScriptDir $f
    $dst = Join-Path $TmpDir $f
    # Chuyen CRLF -> LF cho Linux
    $content = [System.IO.File]::ReadAllText($src) -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($dst, $content, (New-Object System.Text.UTF8Encoding($false)))
    $ScpList += $dst
  }

  $EnvSrc = Join-Path $ScriptDir ".env"
  if (Test-Path $EnvSrc) {
    $EnvDst = Join-Path $TmpDir ".env"
    $envContent = [System.IO.File]::ReadAllText($EnvSrc) -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($EnvDst, $envContent, (New-Object System.Text.UTF8Encoding($false)))
    $ScpList += $EnvDst
  }

  $ScpList += $LocalDetModel
  if (Test-Path $LocalRecModel) { $ScpList += $LocalRecModel }
  if (Test-Path $LocalFaceBin)  { $ScpList += $LocalFaceBin }
  if (Test-Path $LocalLegacyBin) { $ScpList += $LocalLegacyBin }

  $Target = "${LuckfoxUser}@${LuckfoxIP}"

  Write-Host "[1/3] Tao thu muc va don tien trinh cu tren $Target ..." -ForegroundColor Cyan
  ssh $Target "mkdir -p '$RemoteDir' && killall -9 python3 rknn_face_daemon rknn_retinaface_daemon 2>/dev/null || true"

  Write-Host "[2/3] Day tat ca file code, UI, model va binary sang $RemoteDir ..." -ForegroundColor Cyan
  scp @ScpList "${Target}:${RemoteDir}/"

  Write-Host "[3/3] Cap quyen va khoi chay server nen..." -ForegroundColor Cyan
  $RemoteCmd = @"
chmod +x '$RemoteDir/luckfox_vision_node.py' '$RemoteDir/rknn_face_daemon' '$RemoteDir/rknn_retinaface_daemon' 2>/dev/null || true
export LD_LIBRARY_PATH="/oem/usr/lib:/usr/lib:/lib:`${LD_LIBRARY_PATH:-}"
nohup python3 '$RemoteDir/luckfox_vision_node.py' > '$LogFile' 2>&1 < /dev/null &
PID=`$!
sleep 2
if kill -0 `$PID 2>/dev/null; then
  echo "[OK] Server dang chay PID=`$PID -> http://${LuckfoxIP}:8080"
else
  echo "[X] Server bi tat!"
fi
echo "--- LOG ---"
cat '$LogFile' 2>/dev/null || true
"@ -replace "`r`n", "`n"

  $RemoteCmd | ssh $Target "sh -s"
} finally {
  Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
