"""Download and unpack Google Speech Commands v0.02 into data/speech_commands/.

The dataset has ~105,000 one-second 16 kHz clips from ~2,600 speakers.
We use it as the pool of "other people" (impostors) and for training the
CNN speaker embedding. File names look like:
    <word>/<speaker_id>_nohash_<n>.wav
so the speaker ID is the part before "_nohash_".

Usage:
    python -m scripts.download_speech_commands
    python -m scripts.download_speech_commands --keep-archive

Safe to re-run: a finished download or unpack is skipped, and a stopped
download resumes where it left off.
"""

import argparse
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from src import config

CHUNK = 1024 * 1024  # read 1 MB at a time


def download(url: str, dest: Path) -> None:
    """Download url to dest, resuming from dest.part if it exists."""
    if dest.exists():
        print(f"Archive already downloaded: {dest}")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0

    # Ask the server only for the bytes we don't have yet.
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as err:
        if err.code == 416:          # "range not satisfiable" = already complete
            part.rename(dest)
            return
        raise

    with response:
        # 206 = partial content (resume worked); 200 = server sent everything.
        if response.status == 200:
            have = 0
        total = max(have + int(response.headers.get("Content-Length", 0)), 1)
        mode = "ab" if have else "wb"
        if have:
            print(f"Resuming at {have / 1e6:.0f} MB")

        start = time.time()
        done = have
        with open(part, mode) as f:
            while chunk := response.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                speed = (done - have) / 1e6 / max(time.time() - start, 1e-3)
                print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB  "
                      f"({100 * done / total:5.1f} %)  {speed:5.1f} MB/s",
                      end="", flush=True)
        print()

    part.rename(dest)
    print(f"Saved {dest}")


def extract(archive: Path, out_dir: Path) -> None:
    """Unpack the .tar.gz into out_dir (skipped if already done)."""
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"Already extracted: {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting to {out_dir} (a few minutes) ...")
    with tarfile.open(archive, "r:gz") as tar:
        # filter="data" blocks unsafe paths (absolute paths, "..", links).
        tar.extractall(out_dir, filter="data")
    marker.touch()


def summarise(out_dir: Path) -> None:
    """Print clip, word and speaker counts so you can check the download."""
    wavs = [p for p in out_dir.glob("*/*.wav") if p.parent.name != "_background_noise_"]
    words = {p.parent.name for p in wavs}
    speakers = {p.stem.split("_nohash_")[0] for p in wavs}
    print(f"Clips: {len(wavs)}   Words: {len(words)}   Speakers: {len(speakers)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep-archive", action="store_true",
                        help="keep the .tar.gz after unpacking (default: delete it)")
    args = parser.parse_args()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = config.DATA_DIR / "speech_commands_v0.02.tar.gz"
    out_dir = config.SPEECH_COMMANDS_DIR

    if not (out_dir / ".extracted").exists():
        download(config.SPEECH_COMMANDS_URL, archive)
        extract(archive, out_dir)
        if not args.keep_archive:
            archive.unlink()
            print("Deleted archive (use --keep-archive to keep it)")

    summarise(out_dir)


if __name__ == "__main__":
    main()
