"""Smoke test: every package imports and the shared config is consistent."""

import importlib

from src import config


def test_packages_import():
    for name in ["src.features", "src.hdc", "src.cnn", "src.eval"]:
        importlib.import_module(name)


def test_config_values():
    assert config.SAMPLE_RATE == 16_000
    assert config.FRAME_SAMPLES == 320          # 20 ms at 16 kHz
    assert config.N_FRAMES == 50                # 1 s clip / 20 ms
    assert config.N_MELS == 40
    assert config.HDC_DIM == 10_000
