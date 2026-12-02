# Owner-only voice verification with HDC

Offline speaker verification using Hyperdimensional Computing (HDC), with a
small CNN as a benchmark.

- Phase 1: laptop (Python)
- Phase 2: ESP32-S3 N16R8 + INMP441 (ESP-IDF, C++), in `firmware/`

## Folder layout

| Folder | Contents |
|---|---|
| `data/` | Datasets, recordings, models, results (not in git, created by the scripts) |
| `scripts/` | Dataset download and microphone recording |
| `src/config.py` | Shared constants (sample rate, mel bands, HDC size, paths) |
| `src/features/` | High-pass filter + log-mel features |
| `src/hdc/` | HDC encoder, profile, verification |
| `src/cnn/` | CNN baseline |
| `src/eval/` | FAR / FRR / EER, ROC, latency, drift test |
| `web/` | Accept/reject + live transcript page |
| `firmware/` | ESP32 code (Phase 2) |
| `tests/` | pytest tests |

## Setup (Windows, PowerShell)

Requires Python 3.10 or newer. Run every command from the repo root.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   ```

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the script, run this once, then activate again:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

2. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Check the install:

   ```powershell
   python -m pytest -q
   ```

   Expected: `2 passed`.

## Run

Activate the virtual environment first (`.\.venv\Scripts\Activate.ps1`).

### 1. Download Google Speech Commands (~2.4 GB)

```powershell
python -m scripts.download_speech_commands
```

Expected last line: `Clips: 105829   Words: 35   Speakers: 2618`.
If the download stops, run the same command again to resume.

### 2. Record your wake phrase

List microphones (the default input is marked `>`):

```powershell
python -m scripts.record_owner --list-devices
```

Record 30 clips of yourself (pick one phrase and say it the same way each time):

```powershell
python -m scripts.record_owner --session day1 --count 30
```

Optional: record other people saying the same phrase as extra impostors:

```powershell
python -m scripts.record_owner --speaker friend_a --session day1 --count 10
```

Clips are saved to `data/recordings/<speaker>/<session>/clip_000.wav`.
Record more sessions later (e.g. `--session noisy`, `--session week2`) for the drift test.
