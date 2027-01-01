# install_rocm.ps1 : Kandinsky3D on an AMD GPU (Windows 10/11). No administrator rights, no Visual Studio, nothing outside this folder.
#   powershell -ExecutionPolicy Bypass -File install_rocm.ps1                 detects the GPU
#   powershell -ExecutionPolicy Bypass -File install_rocm.ps1 -Gfx gfx1030    sets it by hand (RX 6800/6900; gfx1032 = RX 6600 ...)
# Needs: a current AMD driver, the Microsoft Visual C++ runtime, about 25 GB for the environment.
# Put the repository into a short folder such as C:\k3d: some file names inside are long.
param([string]$Gfx, [string]$Wheels, [switch]$SkipChecks)
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Set-Location $PSScriptRoot
$Index = 'https://stable.repo.amd.com/rocm/whl-next/'; $Rocm = '10.2.0'; $Torch = "2.15.0+rocm$Rocm"; $Vision = "0.29.2+rocm$Rocm"
$Release = 'https://github.com/Hynkzz/Kandinsky3D-ROCm/releases/download/windows-wheels'
$Venv = "$PSScriptRoot\.venv"; $Python = "$Venv\Scripts\python.exe"; $Local = "$PSScriptRoot\.local"

function Run($File) {   # native programs do not stop a PowerShell script when they fail
    & $File @args
    if ($LASTEXITCODE) { throw "$File failed with code $LASTEXITCODE" }
}

if (-not $Gfx) {
    $table = [ordered]@{
        'RX 9070' = 'gfx1201'; 'RX 90[56]0' = 'gfx1200'
        'RX 79\d0' = 'gfx1100'; 'RX 7[78]\d0' = 'gfx1101'; 'RX 76\d0' = 'gfx1102'
        'RX 6[89]\d0' = 'gfx1030'; 'RX 67\d0' = 'gfx1031'; 'RX 66\d0' = 'gfx1032'; 'RX 6[45]\d0' = 'gfx1034'
        'RX 5[67]00' = 'gfx1010'; 'RX 5[35]00' = 'gfx1012'
    }
    $names = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
    foreach ($pattern in $table.Keys) { if (-not $Gfx -and ($names -match $pattern)) { $Gfx = $table[$pattern] } }
    if (-not $Gfx) { throw "No supported AMD graphics card found ($($names -join ', ')). Set it by hand with -Gfx." }
}
Write-Host "==> GPU $Gfx"
if (-not (Test-Path "$env:SystemRoot\System32\vcruntime140_1.dll")) {
    throw 'The Microsoft Visual C++ runtime is missing. Install https://aka.ms/vs/17/release/vc_redist.x64.exe and run this script again.'
}

if (-not (Test-Path $Python)) {
    $uv = "$Local\uv\uv.exe"
    if (-not (Test-Path $uv)) {
        New-Item -ItemType Directory -Force "$Local\uv" | Out-Null
        Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile "$Local\uv.zip"
        Expand-Archive -Force "$Local\uv.zip" "$Local\uv"; Remove-Item "$Local\uv.zip"
    }
    $env:UV_PYTHON_INSTALL_DIR = "$Local\python"; $env:UV_CACHE_DIR = "$Local\uv-cache"
    Run $uv venv -q --seed --managed-python -p 3.12 $Venv
}
Write-Host "==> PyTorch $Torch (several GB, no output until it is done)"
# pip, not uv: on Windows uv rejects AMD's wheel because one of its commands is called "amdclang++"
Run $Python -m pip install -q --no-cache-dir --disable-pip-version-check --index-url $Index --extra-index-url https://pypi.org/simple `
    "torch[device-$Gfx]==$Torch" "torchvision[device-$Gfx]==$Vision" "rocm[libraries,device-$Gfx]==$Rocm" triton-windows==3.9.0.post30 `
    psutil numpy==2.1.3 scipy==1.15.1 trimesh==4.6.2 mapbox-earcut==2.0.0 libigl==2.6.1 opencv-python-headless==4.11.0.86 `
    diffusers==0.35.1 transformers==4.57.6 timm==1.0.22 'kornia>=0.8.2' huggingface-hub==0.35.3 accelerate==1.12.0 einops==0.8.1 safetensors `
    OpenEXR==3.5.5 xatlas==0.0.9 'setuptools>=77.0.3,<81' wheel
Set-Content -Encoding ascii "$Venv\gpu_arch" $Gfx

Write-Host '==> Kandinsky3D kernels'
if (-not $Wheels) {
    $Wheels = "$Local\wheels-$Gfx"
    New-Item -ItemType Directory -Force $Wheels | Out-Null
    try { Invoke-WebRequest -UseBasicParsing "$Release/wheels-$Gfx.zip" -OutFile "$Local\wheels.zip" }
    catch { throw "There are no ready kernels for $Gfx yet ($Release/wheels-$Gfx.zip)." }
    Expand-Archive -Force "$Local\wheels.zip" $Wheels; Remove-Item "$Local\wheels.zip"
}
$files = @(Get-ChildItem "$Wheels\*.whl" | ForEach-Object { $_.FullName })
if ($files.Count -lt 2) { throw "Expected two wheels in $Wheels" }
Run $Python -m pip install -q --disable-pip-version-check --no-deps --force-reinstall $files
Run $Python -m pip install -q --disable-pip-version-check --no-deps --no-build-isolation .\kandinsky3d

if (-not $SkipChecks) {
    Run $Python tests\rocm_ops_check.py "$Local\ops.npz"
    Run $Python tests\rocm_triton_check.py
    Run $Python tests\rocm_attention_check.py
}
Write-Host 'Done: .venv\Scripts\python generate.py image.png mesh.glb'
