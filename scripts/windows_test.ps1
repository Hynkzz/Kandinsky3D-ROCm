# scripts/windows_test.ps1 : tries this port on a Windows computer with an AMD card and writes a short report.
#   irm https://raw.githubusercontent.com/Hynkzz/Kandinsky3D-ROCm/rdna2/scripts/windows_test.ps1 | iex
# Everything goes into C:\k3d (about 20 GB). No administrator rights; delete the folder to remove it all.
# The report holds the card, memory sizes, versions and test results. It stays on this computer until you send it.
& {
    $ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $Branch = 'rdna2'; $Root = 'C:\k3d'; $Report = "$Root\report.txt"
    $drive = Get-PSDrive C
    if (-not (Test-Path "$Root\.venv") -and $drive.Free -lt 30GB) { Write-Host "Only $([int]($drive.Free / 1GB)) GB free on C:, 30 GB needed."; return }
    New-Item -ItemType Directory -Force $Root | Out-Null
    Invoke-WebRequest -UseBasicParsing "https://github.com/Hynkzz/Kandinsky3D-ROCm/archive/refs/heads/$Branch.zip" -OutFile "$Root\source.zip"
    Expand-Archive -Force "$Root\source.zip" "$Root\source"; Remove-Item "$Root\source.zip"
    Copy-Item -Recurse -Force "$Root\source\*\*" $Root; Remove-Item -Recurse -Force "$Root\source"
    $start = Get-Date
    $card = @(); if ($env:K3D_GFX) { $card = '-Gfx', $env:K3D_GFX }   # for computers where the card is not recognised
    $python = "$Root\.venv\Scripts\python.exe"
    "Kandinsky3D on Windows, $(Get-Date -Format yyyy-MM-dd)" | Set-Content -Encoding utf8 $Report
    Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name), driver $($_.DriverVersion)" } | Add-Content -Encoding utf8 $Report
    $ErrorActionPreference = 'Continue'   # messages of native programs are not errors
    try {
        # a separate process, because Windows does not run script files by default
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\install_rocm.ps1" -SkipChecks @card 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Out-Host
        if ($LASTEXITCODE) { throw "the installer failed: $(($lines | Select-Object -Last 12) -join "`n")" }
        "installed in $([int]((Get-Date) - $start).TotalMinutes) minutes" | Add-Content -Encoding utf8 $Report
        Set-Location $Root
        foreach ($test in @('rocm_speed_check.py'), @('rocm_attention_check.py'), @('rocm_triton_check.py'), @('rocm_ops_check.py', "$Root\.local\ops.npz")) {
            Write-Host "==> $($test[0])"
            "`n== $($test[0])" | Add-Content -Encoding utf8 $Report
            $name, $rest = $test
            & $python -W ignore "tests\$name" @rest 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Out-Host
            $lines | Where-Object { $_ -notmatch 'MIOpen: Warning|RemoteException' } | Select-Object -Last 60 | ForEach-Object { $_.Replace($env:USERNAME, 'USER').Replace($env:COMPUTERNAME, 'COMPUTER') } | Add-Content -Encoding utf8 $Report
        }
    } catch { "STOPPED: $_" | Tee-Object -Variable stop | Add-Content -Encoding utf8 $Report; Write-Host $stop }
    Write-Host "`nFinished. Report: $Report"
    Start-Process notepad.exe $Report
}
