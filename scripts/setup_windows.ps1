# Windows PowerShell setup script for OSCAR
$ErrorActionPreference = "Stop"

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Add your GEMINI_API_KEY inside .env for Gemini mode."
}

Write-Host "Setup complete!"
Write-Host "Run offline mock mode : .\.venv\Scripts\python.exe main.py --text --mock-llm --show-latency"
Write-Host "Run Gemini text mode  : .\.venv\Scripts\python.exe main.py --text"
Write-Host "Run voice mode        : .\.venv\Scripts\python.exe main.py"
Write-Host "Run tests             : .\.venv\Scripts\python.exe -m pytest -v"
