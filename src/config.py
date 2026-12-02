"""Shared settings for the whole project.

Every module imports its constants from here, so the feature extractor,
the HDC encoder, the CNN and the evaluation all agree on the same numbers.
The same values are reused later in the ESP32 firmware (Phase 2).
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
# Project root = the folder that contains src/
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                      # gitignored
SPEECH_COMMANDS_DIR = DATA_DIR / "speech_commands"   # Google Speech Commands
SPEECH_COMMANDS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/"
    "speech_commands_v0.02.tar.gz"
)
# Your own clips: data/recordings/<speaker>/<session>/clip_000.wav
# speaker "owner" = you; any other name = extra impostor voices.
# session = when/where it was recorded (e.g. day1, noisy, week2) for drift tests.
RECORDINGS_DIR = DATA_DIR / "recordings"
OWNER_NAME = "owner"
MODELS_DIR = DATA_DIR / "models"              # saved HDC profiles / CNN weights
RESULTS_DIR = DATA_DIR / "results"            # plots and metric tables
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"    # .txt transcripts from Whisper

# ---------------------------------------------------------------- audio
SAMPLE_RATE = 16_000        # Hz, mono
CLIP_SECONDS = 1.0          # every clip is padded / cut to exactly 1 s
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)   # 16000

# ---------------------------------------------------------------- features
HIGHPASS_HZ = 80            # removes rumble and DC offset
N_MELS = 40                 # number of log-mel bands
FRAME_MS = 20               # frame length (and hop): 20 ms
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000   # 320 samples
N_FFT = 512                 # next power of two above 320
N_FRAMES = CLIP_SAMPLES // FRAME_SAMPLES          # 50 frames per 1 s clip

# ---------------------------------------------------------------- HDC
HDC_DIM = 10_000            # bits per hypervector
HDC_LEVELS = 16             # quantisation levels for band energy
HDC_SEED = 42               # fixed seed -> identical item memory every run

# ---------------------------------------------------------------- misc
RANDOM_SEED = 0             # for data splits and CNN training
