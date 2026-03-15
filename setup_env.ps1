# GPU Splitter - Environment Setup Script
# Run this script in PowerShell to set up the virtual environment and dependencies.

$ErrorActionPreference = "Stop"
$ProjectDir = $PSScriptRoot

Write-Host "=== GPU Splitter Setup ===" -ForegroundColor Cyan
Write-Host ""

# Step 1: Create virtual environment
$VenvDir = Join-Path $ProjectDir ".venv"
if (-Not (Test-Path $VenvDir)) {
    Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv $VenvDir
    Write-Host "  Virtual environment created at $VenvDir" -ForegroundColor Green
} else {
    Write-Host "[1/4] Virtual environment already exists." -ForegroundColor Green
}

# Step 2: Activate
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
$ActivateScript = Join-Path $VenvDir "Scripts\Activate.ps1"
. $ActivateScript
Write-Host "  Activated." -ForegroundColor Green

# Step 3: Install llama-cpp-python with CUDA support (pre-built wheel)
Write-Host "[3/4] Installing llama-cpp-python with CUDA support..." -ForegroundColor Yellow
Write-Host "  This downloads a pre-built wheel with CUDA - no CUDA toolkit needed." -ForegroundColor DarkGray
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 --upgrade

# Step 4: Install remaining dependencies
Write-Host "[4/4] Installing remaining dependencies..." -ForegroundColor Yellow
pip install pynvml huggingface-hub pyyaml prompt-toolkit rich click --upgrade

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Cyan
Write-Host ""

# Verification
Write-Host "Verifying installation..." -ForegroundColor Yellow
python -c "from llama_cpp import Llama; print('  llama-cpp-python: OK')"
python -c "import pynvml; pynvml.nvmlInit(); count = pynvml.nvmlDeviceGetCount(); print(f'  pynvml: OK ({count} GPU(s) detected)')"
python -c "import huggingface_hub; print('  huggingface-hub: OK')"
python -c "import rich; print('  rich: OK')"
python -c "import click; print('  click: OK')"

Write-Host ""
Write-Host "Ready! Run: python src/main.py info" -ForegroundColor Green
