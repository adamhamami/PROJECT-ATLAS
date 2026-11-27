$ErrorActionPreference = 'Stop'

Write-Host 'PROJECT ATLAS - Windows installation' -ForegroundColor Cyan

$pythonLauncher = Get-Command -Name py -ErrorAction SilentlyContinue
if ($null -eq $pythonLauncher) {
    throw 'Python Launcher py not found. Install Python 3.11 x64 first.'
}

& py -3.11 --version
if ($LASTEXITCODE -ne 0) {
    throw 'Python 3.11 is not installed. Install Python 3.11 x64 and retry.'
}

if (-not (Test-Path -LiteralPath '.venv')) {
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the .venv environment.'
    }
}

$projectRoot = (Get-Location).Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'The virtual environment Python executable was not found.'
}

& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw 'pip upgrade failed.'
}

& $python -m pip install -e '.[dev,api,rag,rerank,research,monitor]'
if ($LASTEXITCODE -ne 0) {
    throw 'Dependency installation failed. Review the pip error above.'
}

Write-Host 'Installation completed.' -ForegroundColor Green
Write-Host 'Next step: copy .env.example to .env and verify the required Ollama models.' -ForegroundColor Green
Write-Host 'GPU note: PyTorch may install a CPU wheel. Use the official PyTorch selector to choose the matching Windows CUDA wheel.' -ForegroundColor Yellow
Write-Host 'After that, verify torch.cuda.is_available() and run scripts\validate_hybrid_rag.ps1.' -ForegroundColor Green
