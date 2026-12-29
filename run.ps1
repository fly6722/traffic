$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$projectParent = Split-Path -Parent $projectRoot
$workspaceRoot = if ((Split-Path -Leaf $projectParent) -eq 'outputs') {
    Split-Path -Parent $projectParent
} else {
    $projectRoot
}
$runtimeRoot = Join-Path $workspaceRoot 'work\car-detection-runtime'
$python = Join-Path $runtimeRoot '.venv\Scripts\python.exe'
$modelPath = Join-Path $projectRoot 'models\yolo11n.onnx'
$modelUrl = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx'
$modelSha256 = '634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b'

if (-not (Test-Path -LiteralPath $python)) {
    New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
    python -m venv (Join-Path $runtimeRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw '建立 Python 虛擬環境失敗。' }
}

$dependenciesReady = $true
try {
    & $python -c 'import cv2, flask, numpy, onnxruntime, requests' 2>$null
    if ($LASTEXITCODE -ne 0) { $dependenciesReady = $false }
} catch {
    $dependenciesReady = $false
}

if (-not $dependenciesReady) {
    & $python -m pip install -r (Join-Path $projectRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw '安裝辨識套件失敗。' }
}

$modelReady = $false
if (Test-Path -LiteralPath $modelPath) {
    $modelReady = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash -eq $modelSha256
}
if (-not $modelReady) {
    $modelDirectory = Split-Path -Parent $modelPath
    New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
    $downloadPath = "$modelPath.download"
    Write-Host '正在下載 YOLO11n ONNX 模型…'
    Invoke-WebRequest -Uri $modelUrl -OutFile $downloadPath
    $downloadHash = (Get-FileHash -LiteralPath $downloadPath -Algorithm SHA256).Hash
    if ($downloadHash -ne $modelSha256) {
        throw '模型檔案 SHA-256 驗證失敗，請檢查網路後重試。'
    }
    Move-Item -LiteralPath $downloadPath -Destination $modelPath -Force
}

Set-Location -LiteralPath $projectRoot
& $python (Join-Path $projectRoot 'server.py')

