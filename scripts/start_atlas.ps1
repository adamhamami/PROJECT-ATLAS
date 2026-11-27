$ErrorActionPreference = "Stop"

$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found. Run scripts\install_windows.ps1 first."
}

if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            [Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), "Process")
        }
    }
}

$env:PYTHONPATH = Join-Path (Get-Location) "src"
$hostAddress = if ($env:ATLAS_API_HOST) { $env:ATLAS_API_HOST } else { "127.0.0.1" }
$port = if ($env:ATLAS_API_PORT) { [int]$env:ATLAS_API_PORT } else { 8765 }
if ($hostAddress -notin @("127.0.0.1", "localhost", "::1")) {
    throw "PROJECT ATLAS only binds to loopback addresses in the local MVP."
}
& $python -m uvicorn atlas.api.app:app --host $hostAddress --port $port
