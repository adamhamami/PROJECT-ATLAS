$ErrorActionPreference = "Stop"
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Virtual environment not found. Run scripts\install_windows.ps1 first." }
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
& $python scripts\validate_hybrid_rag.py --require-reranker --require-cuda @args
if ($LASTEXITCODE -ne 0) { throw "Live Hybrid RAG validation failed or was blocked. Inspect reports\live_hybrid_rag_validation.json." }
