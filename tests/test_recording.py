"""Tests for the recording helpers (no microphone needed)."""

import numpy as np

from scripts.record_owner import level_warning, loudest_window, next_index


def test_loudest_window_finds_the_speech():
    audio = np.zeros(24_000, dtype=np.float32)       # 1.5 s of silence
    audio[10_000:12_000] = 0.5                       # a burst of "speech"
    clip = loudest_window(audio, 16_000)
    assert len(clip) == 16_000
    assert np.sum(clip == 0.5) == 2_000              # the whole burst is kept


def test_loudest_window_pads_short_input():
    clip = loudest_window(np.ones(100, dtype=np.float32), 16_000)
    assert len(clip) == 16_000
    assert clip[:100].sum() == 100 and clip[100:].sum() == 0


def test_level_warning():
    assert "quiet" in level_warning(np.full(10, 0.001))
    assert "clipping" in level_warning(np.full(10, 1.0))
    assert level_warning(np.full(10, 0.3)) is None


def test_next_index(tmp_path):
    assert next_index(tmp_path) == 0
    (tmp_path / "clip_000.wav").touch()
    (tmp_path / "clip_004.wav").touch()
    assert next_index(tmp_path) == 5
