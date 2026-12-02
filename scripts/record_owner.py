"""Record 1-second wake-phrase clips from the laptop microphone.

Each take records 1.5 s, then keeps the loudest 1.0 s window, so you
don't have to time your speech exactly. Clips are saved as 16 kHz mono
16-bit WAV files in:
    data/recordings/<speaker>/<session>/clip_000.wav

Usage:
    python -m scripts.record_owner --session day1 --count 30
    python -m scripts.record_owner --speaker friend_a --session day1 --count 10
    python -m scripts.record_owner --list-devices

Controls during recording:
    Enter      record the next clip
    r + Enter  redo the previous clip
    q + Enter  quit
"""

import argparse
from pathlib import Path

import numpy as np

from src import config

RECORD_SECONDS = 1.5       # recorded per take; trimmed to CLIP_SECONDS
TOO_QUIET = 0.02           # peak below this (full scale = 1.0) -> warn
CLIPPING = 0.99            # peak at or above this -> warn


def loudest_window(audio: np.ndarray, length: int) -> np.ndarray:
    """Return the `length`-sample window of `audio` with the most energy.

    Uses a running sum of squared samples, so every window is scored in
    one pass. Shorter input is zero-padded at the end.
    """
    if len(audio) <= length:
        return np.pad(audio, (0, length - len(audio)))
    energy = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    window_energy = energy[length:] - energy[:-length]   # energy of each window
    start = int(np.argmax(window_energy))
    return audio[start:start + length]


def level_warning(clip: np.ndarray) -> str | None:
    """Return a warning if the clip is too quiet or clipping, else None."""
    peak = float(np.max(np.abs(clip)))
    if peak < TOO_QUIET:
        return f"too quiet (peak {peak:.3f}) - speak louder or move closer"
    if peak >= CLIPPING:
        return f"clipping (peak {peak:.3f}) - speak softer or move back"
    return None


def next_index(folder: Path) -> int:
    """Continue numbering after any clips already in the folder."""
    numbers = [int(p.stem.split("_")[1]) for p in folder.glob("clip_*.wav")]
    return max(numbers) + 1 if numbers else 0


def record_take(device) -> np.ndarray:
    """Record RECORD_SECONDS from the mic and return 1 s of float32 audio."""
    import sounddevice as sd   # imported here so the tests don't need a mic

    n = int(RECORD_SECONDS * config.SAMPLE_RATE)
    audio = sd.rec(n, samplerate=config.SAMPLE_RATE, channels=1,
                   dtype="float32", device=device)
    sd.wait()
    return loudest_window(audio[:, 0], config.CLIP_SAMPLES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speaker", default=config.OWNER_NAME,
                        help="whose voice this is (default: owner)")
    parser.add_argument("--session", default="day1",
                        help="label for when/where it was recorded, e.g. day1, noisy")
    parser.add_argument("--count", type=int, default=30, help="clips to record")
    parser.add_argument("--device", default=None,
                        help="input device number or name (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true",
                        help="print audio devices and exit")
    args = parser.parse_args()

    import sounddevice as sd
    import soundfile as sf

    if args.list_devices:
        print(sd.query_devices())
        return

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    folder = config.RECORDINGS_DIR / args.speaker / args.session
    folder.mkdir(parents=True, exist_ok=True)

    index = next_index(folder)
    last_path = None
    saved = 0
    print(f"Saving to {folder}")
    print(f"Mic: {sd.query_devices(device, 'input')['name']}")
    print("Enter = record, r + Enter = redo last, q + Enter = quit\n")

    while saved < args.count:
        key = input(f"[{saved + 1}/{args.count}] Ready? ").strip().lower()
        if key == "q":
            break
        if key == "r":
            if last_path is None:
                print("  Nothing to redo yet.")
                continue
            last_path.unlink()            # delete the previous clip, reuse its number
            index -= 1
            saved -= 1
            print(f"  Deleted {last_path.name}, record it again.")
            last_path = None
            continue

        print("  Speak now ...", end="", flush=True)
        clip = record_take(device)
        print(" done.")

        warning = level_warning(clip)
        if warning:
            print(f"  WARNING: {warning}. Clip saved; type r to redo it.")

        last_path = folder / f"clip_{index:03d}.wav"
        sf.write(last_path, clip, config.SAMPLE_RATE, subtype="PCM_16")
        print(f"  Saved {last_path.name}")
        index += 1
        saved += 1

    total = len(list(folder.glob("clip_*.wav")))
    print(f"\nDone. {total} clips in {folder}")


if __name__ == "__main__":
    main()
