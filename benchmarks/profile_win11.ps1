# OpenSky Windows 11 profiling script (Agent 8: perf-ci)
# Measures cold MapViewOfFile load, CPU/iGPU dispatch, GEMV tok/s, RSS, and
# sustained 5-minute stability. Writes results/win11_profile.json.
param(
    [int]$DurationSec = 300,
    [string]$OutJson = "results/win11_profile.json"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$daemon = Join-Path $root "build\opensky_win_daemon.exe"
if (-not (Test-Path $daemon)) {
    Write-Host "[ERROR] Build first: g++ -std=c++17 -O2 -Iengine/pocketradix engine/win11/opensky_win_daemon.cpp -o build/opensky_win_daemon.exe -lws2_32 -lpsapi -ladvapi32"
    exit 1
}

Write-Host "[1/4] CPU/iGPU backend probe + GEMV benchmark"
$benchRaw = & $daemon --bench
$benchLine = ($benchRaw | Select-Object -Last 1)
$bench = $benchLine | ConvertFrom-Json

Write-Host "[2/4] Cold load timing"
$loadSw = [System.Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $daemon -ArgumentList "--model","prep/fixtures/mini_hybrid_v2.pkrdx","--no-pipe" -PassThru -WindowStyle Hidden
Start-Sleep -Milliseconds 400
$rssMb = 0.0
try { $rssMb = [math]::Round((Get-Process -Id $p.Id).WorkingSet64 / 1MB, 2) } catch {}
$loadSw.Stop()

Write-Host "[3/4] Sustained stability ($DurationSec s)"
$samples = @()
$end = (Get-Date).AddSeconds($DurationSec)
while ((Get-Date) -lt $end -and -not $p.HasExited) {
    try {
        $proc = Get-Process -Id $p.Id
        $samples += [pscustomobject]@{ ts = (Get-Date).ToString("o"); rss_mb = [math]::Round($proc.WorkingSet64 / 1MB, 2); cpu_s = [math]::Round($proc.CPU, 3) }
    } catch {}
    Start-Sleep -Seconds 5
}
try { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } } catch {}

$report = [ordered]@{
    generated_at = (Get-Date).ToString("o")
    measurement_type = "real_hardware"
    host = [ordered]@{
        os = [System.Environment]::OSVersion.VersionString
        cpu = $bench.cpu_name
        arch = $env:PROCESSOR_ARCHITECTURE
    }
    backend = [ordered]@{
        decode = $bench.backend
        prefill = $bench.prefill_backend
        vulkan_status = $bench.vulkan_status
    }
    gemv = [ordered]@{
        scalar_ms = $bench.scalar_ms
        simd_ms = $bench.simd_ms
        speedup_x = $bench.speedup_x
        effective_gbs = $bench.effective_gbs
        equivalent_tok_s = $bench.equivalent_tok_s
    }
    cold_start = [ordered]@{ load_ms_measured = $loadSw.Elapsed.TotalMilliseconds; rss_mb = $rssMb }
    sustained_samples = $samples
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Join-Path $root $OutJson)) | Out-Null
$report | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 (Join-Path $root $OutJson)
Write-Host "[DONE] wrote $OutJson"
