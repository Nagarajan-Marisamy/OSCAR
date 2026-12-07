#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add your GEMINI_API_KEY inside .env for Gemini mode."
fi

echo "Setup complete!"
echo "Run offline mock mode : .venv/bin/python main.py --text --mock-llm --show-latency"
echo "Run Gemini text mode  : .venv/bin/python main.py --text"
echo "Run voice mode        : .venv/bin/python main.py"
echo "Run tests             : .venv/bin/python -m pytest -v"
