# scripts/windows_generate.ps1 : makes a first model on a Windows computer where windows_test.ps1 has already run.
#   irm https://raw.githubusercontent.com/Hynkzz/Kandinsky3D-ROCm/rdna2/scripts/windows_generate.ps1 | iex
# Downloads the shape model (15 GB) into C:\k3d\models and writes C:\k3d\output\chair.glb and C:\k3d\report-model.txt.
# The image encoder DINOv3 cannot be downloaded without Meta's permission: put its files into C:\k3d\dinov3 first.
# Only measure where the time goes (ten to twenty minutes, writes C:\k3d\report-profile.txt): $env:K3D_TASK = 'profile'
# Another picture: $env:K3D_IMAGE = 'C:\picture.png' (transparent background). Other step counts: $env:K3D_STEPS = '30'
& {
    $ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $Branch = 'rdna2'; $Root = 'C:\k3d'; $Profile3D = $env:K3D_TASK -eq 'profile'
    $Report = if ($Profile3D) { "$Root\report-profile.txt" } else { "$Root\report-model.txt" }
    $python = "$Root\.venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { Write-Host 'Run windows_test.ps1 first.'; return }
    if (-not (Test-Path "$Root\dinov3\model.safetensors")) { Write-Host "DINOv3 is missing: copy config.json, preprocessor_config.json and model.safetensors into $Root\dinov3."; return }
    $free = (Get-PSDrive C).Free
    if (-not (Test-Path "$Root\models") -and $free -lt 20GB) { Write-Host "Only $([int]($free / 1GB)) GB free on C:, 20 GB needed."; return }
    Invoke-WebRequest -UseBasicParsing "https://github.com/Hynkzz/Kandinsky3D-ROCm/archive/refs/heads/$Branch.zip" -OutFile "$Root\source.zip"
    Expand-Archive -Force "$Root\source.zip" "$Root\source"; Remove-Item "$Root\source.zip"
    Copy-Item -Recurse -Force "$Root\source\*\*" $Root; Remove-Item -Recurse -Force "$Root\source"
    Set-Location $Root
    $card = @(); if ($env:K3D_GFX) { $card = '-Gfx', $env:K3D_GFX }
    $image = if ($env:K3D_IMAGE) { $env:K3D_IMAGE } else { "$Root\assets\rocm\chair.png" }
    $steps = if ($env:K3D_STEPS) { $env:K3D_STEPS } else { '15' }
    $env:HF_HOME = "$Root\models"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; $env:PYTHONUNBUFFERED = '1'
    "Kandinsky3D on Windows, $(if ($Profile3D) { 'profile' } else { "model with $steps steps" }), $(Get-Date -Format yyyy-MM-dd)" | Set-Content -Encoding utf8 $Report
    $memory = Get-CimInstance Win32_OperatingSystem
    "system memory: {0:n1} of {1:n1} GB free" -f ($memory.FreePhysicalMemory / 1MB), ($memory.TotalVisibleMemorySize / 1MB) | Add-Content -Encoding utf8 $Report
    function Report-Lines($lines) {   # without progress bars, harmless warnings and names
        $lines | Where-Object { $_ -notmatch 'MIOpen: Warning|RemoteException|Loading|origami' -and ($_ -notmatch '\d/\d+ \[' -or $_ -match '100%') } | Select-Object -Last 150 |
            ForEach-Object { $_.Replace($env:USERNAME, 'USER').Replace($env:COMPUTERNAME, 'COMPUTER') } | Add-Content -Encoding utf8 $Report
    }
    $ErrorActionPreference = 'Continue'   # messages of native programs are not errors
    try {
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\install_rocm.ps1" -SkipChecks @card 2>&1 | ForEach-Object { "$_" } | Out-Host
        if ($LASTEXITCODE) { throw 'the installer failed' }
        Write-Host '==> shape model, 15 GB. An interrupted download goes on where it stopped.'
        & $python -c "from huggingface_hub import snapshot_download; snapshot_download('ai-forever/Kandinsky3D-geo')"
        if ($LASTEXITCODE) { throw 'the download failed; paste the line again to go on' }
        if ($Profile3D) {
            Write-Host '==> measuring. The screen may stutter.'
            Invoke-WebRequest -UseBasicParsing "https://github.com/Hynkzz/Kandinsky3D-ROCm/releases/download/windows-wheels/chair-latents.pt" -OutFile "$Root\.local\chair-latents.pt"
            & $python -W ignore tests\rocm_profile.py "$Root\.local\chair-latents.pt" --dino "$Root\dinov3" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Out-Host
            "finished with code $LASTEXITCODE" | Add-Content -Encoding utf8 $Report
            Report-Lines $lines
            return
        }
        Write-Host '==> making the model. The screen may stutter.'
        $start = Get-Date
        & $python -W ignore generate.py $image "$Root\output\chair.glb" --dino "$Root\dinov3" --steps $steps 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Out-Host
        $code = $LASTEXITCODE
        "finished with code $code in {0:n1} minutes" -f ((Get-Date) - $start).TotalMinutes | Add-Content -Encoding utf8 $Report
        Report-Lines $lines
    } catch { "STOPPED: $_" | Tee-Object -Variable stop | Add-Content -Encoding utf8 $Report; Write-Host $stop
    } finally { Write-Host "`nFinished. Report: $Report"; Start-Process notepad.exe $Report }
    if (Test-Path "$Root\output\chair.glb") { Start-Process explorer.exe "/select,$Root\output\chair.glb" }
}
