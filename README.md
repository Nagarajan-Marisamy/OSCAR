# OSCAR — Open-source Speech-driven Command and Automation Responder

**OSCAR** is a lightweight, CPU-friendly, voice-only personal AI assistant built with Python 3.11+. It is designed for low-resource hardware (such as an AMD Ryzen 3 CPU with 8 GB RAM and no GPU) and emphasizes **tool safety, explicit confirmation, auditability, and prompt-injection defense**.

> **Note on Home Automation:** Physical ESP32/MQTT hardware is not connected in this milestone. Home control runs through `oscar/tools/home_mock.py` (`mock_home_control`), which keeps simulated state in memory and logs the exact MQTT topic and JSON payload a real device would receive.

---

## Features

- **Dual Modes**: Full voice mode (`python main.py`) and keyboard development mode (`python main.py --text`), plus offline scripted mode (`--mock-llm`) requiring zero API keys or internet.
- **CPU-Friendly Voice Pipeline**:
  - Wake word via `openWakeWord` with automatic push-to-talk fallback when no custom `"hey oscar"` model is present.
  - Offline speech-to-text via `faster-whisper` (`base`, `int8` on CPU).
  - Offline text-to-speech via `Piper` with automatic fallback to `pyttsx3`.
  - Silence-based voice activity detection and stage-by-stage latency logging (`--show-latency`).
- **Modular LLM Layer**: Official `google-genai` SDK provider (with HTTP 429/network single retry), offline `MockLLMProvider`, and documented `GroqLLMProvider` / `OllamaLLMProvider` stubs.
- **Auto-Discovered Tools**: Drop a `Tool` subclass in `oscar/tools/` and `ToolRegistry` registers it and validates JSON-schema arguments automatically.
- **Security-First Safety Layer**:
  - Risk levels (`LOW`, `MEDIUM`, `HIGH`) enforced before any tool executes.
  - Spoken/typed yes-or-no confirmation for `MEDIUM`/`HIGH` tools (unclear or timed-out answers count as NO).
  - Append-only JSON-lines audit log (`logs/audit.jsonl`) with secret redaction.
  - Indirect prompt-injection defense wrapping external text inside `[UNTRUSTED_DATA]...[/UNTRUSTED_DATA]`.

---

## Architecture

```text
Mic / Keyboard
      |
      v
[Wake Word / Push-to-Talk] --> [faster-whisper STT (CPU int8)]
                                         |
                                         v
[Piper / pyttsx3 TTS] <--- [OSCAR Agent Loop + Bounded State] <---> [Gemini / Mock LLM]
                                         |
                                         v
                       [Safety Gate: Schema + Risk Policy + Yes/No]
                                         |
                          +--------------+--------------+
                          |                             |
                          v                             v
               [Auto-Discovered Tools]        [Audit Log (JSONL)]
         (time, timer, web_search, mock_home)
```

For a deeper walkthrough, see [docs/architecture.md](docs/architecture.md).

---

## Setup

### 1. Windows (PowerShell)

```powershell
# Or run: .\scripts\setup_windows.ps1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Linux (Ubuntu / Debian)

Install PortAudio and eSpeak system libraries first so `sounddevice` and `pyttsx3` work cleanly:

```bash
sudo apt-get update && sudo apt-get install -y python3-venv portaudio19-dev espeak-ng
# Or run: bash scripts/setup_linux.sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

### 3. Configure Your Free Gemini API Key

1. Visit **Google AI Studio** (<https://aistudio.google.com/>) and sign in with a Google account.
2. Click **Get API key** -> **Create API key**.
3. Open `.env` (never commit `.env` to Git) and add your key:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
4. Check Google AI Studio for currently available free models and update `llm.gemini_model` in `oscar/config/config.yaml` if needed.

---

## Running OSCAR

### Offline Mock Mode (no API key, no internet, no mic)

```bash
# Windows
.\.venv\Scripts\python.exe main.py --text --mock-llm --show-latency

# Linux
.venv/bin/python main.py --text --mock-llm --show-latency
```

Try typing:
- `turn on the light` -> prompts `"Turn on the light, yes or no?"` -> logs simulated MQTT payload -> `"Okay, light on (simulated)."`
- `what time is it`
- `set a timer for 5 seconds`
- `goodbye`

### Text Mode with Gemini

```bash
# Windows
.\.venv\Scripts\python.exe main.py --text --show-latency

# Linux
.venv/bin/python main.py --text --show-latency
```

Add `--speak` if you also want OSCAR to read replies aloud in text mode.

### Desktop Software Mode (No Commands Needed)

Double-click the **OSCAR** shortcut on your Desktop (or `Launch_OSCAR.bat` / `OSCAR.pyw` in the project folder) to start OSCAR like a normal desktop app with no terminal window.

To recreate the Desktop shortcut on Windows anytime:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_desktop_shortcut.ps1
```

OSCAR automatically detects internet connectivity (`llm.auto_offline_fallback: true`):
- **Online** (with `GEMINI_API_KEY` in `.env` and internet): uses Gemini (`ONLINE // gemini-3.5-flash-lite`).
- **Offline** (no internet or no API key): seamlessly runs offline (`OFFLINE // LOCAL MODE`).

### Desktop HUD Mode via CLI (Hands-Free + Live Speech Stream)

```bash
# Offline mock mode (Windows)
.\.venv\Scripts\python.exe main.py --gui --mock-llm

# Auto online/offline mode + hands-free voice + spoken replies (Windows)
.\.venv\Scripts\python.exe main.py --gui

# Linux
.venv/bin/python main.py --gui
```

The HUD launches in a standalone dark glassmorphic app window (`127.0.0.1`) featuring:
- A 60 FPS Canvas2D **Arc Reactor** with a live audio-reactive circular spectrum.
- **Continuous Hands-Free Listening**: speak anytime without pressing a button per turn, with live partial word recognition displayed while you talk and automatic echo suppression while OSCAR speaks.
- Clear neutral male English voice via Piper (`en_US-joe-medium`) with automatic `pyttsx3` fallback.
- Interactive **APPROVE (YES)** / **DENY (NO)** confirmation alerts (you can also just say `"yes"` or `"no"` aloud), simulated smart-home telemetry, and a live `logs/audit.jsonl` feed.

### Full Voice Mode

```bash
# Windows
.\.venv\Scripts\python.exe main.py

# Linux
.venv/bin/python main.py
```

By default, if no custom `"hey oscar"` wake-word model is set in `oscar/config/config.yaml`, OSCAR starts in **push-to-talk** mode (press `Enter` and speak). Say `"stop"` or `"cancel"` to interrupt/cancel timers, or `"goodbye"` to exit cleanly.

---

## Running Tests

All unit tests run completely offline using mocked audio and `MockLLMProvider`:

```bash
# Windows
.\.venv\Scripts\python.exe -m pytest -v

# Linux
.venv/bin/python -m pytest -v
```

---

## Adding a New Tool

Create a new file inside `oscar/tools/` subclassing `Tool` with `name`, `description`, JSON-schema `parameters`, `risk_level`, and `execute(**kwargs) -> ToolResult`. `ToolRegistry` discovers it automatically on startup. See [docs/adding_a_tool.md](docs/adding_a_tool.md) for a full step-by-step example.

---

## Troubleshooting

- **Microphone not found / `AudioIOError`**:
  - Verify a microphone is connected and OS microphone permissions are enabled for your terminal.
  - On Linux, make sure `portaudio19-dev` / `libportaudio2` is installed.
  - Use `python main.py --text` to develop without a microphone.
- **HTTP 429 Rate Limit / Quota Exhausted**:
  - OSCAR automatically waits briefly and retries once. If the free-tier limit is still exceeded, OSCAR says *"The AI service is busy right now, please try again in a moment"* and keeps running. Wait a few seconds or switch temporarily to `--mock-llm`.
- **Piper TTS missing or no `.onnx` voice model**:
  - OSCAR automatically logs a warning and falls back to `pyttsx3` (offline system speech). To enable Piper, download a `.onnx` + `.onnx.json` voice model into `models/` and set `voice.piper_model_path` in `oscar/config/config.yaml`.

---

## Roadmap

- Real home automation bridge via **ESP32 + MQTT** (`paho-mqtt`) replacing `home_mock.py`
- **Speaker verification** (voice biometrics before allowing `MEDIUM`/`HIGH` tools)
- **Tamil language support** (multilingual Whisper + Tamil TTS voice)
- **Docker packaging** for reproducible deployment
- Expanded **web-access tools** (summarizing pages safely inside the untrusted-data sandbox)

---

## License

MIT License — see [LICENSE](LICENSE).
