#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Telephone audio for the detector: G.711 A-law at 8 kHz in, 16 kHz float out
(what whisper.cpp expects). numpy only; `audioop` is gone since Python 3.13.
"""

import numpy as np


def _alaw_to_linear(byte: int) -> int:
    # ITU-T G.711 A-law expansion (as in the reference g711.c)
    value = byte ^ 0x55
    mantissa = (value & 0x0F) << 4
    segment = (value & 0x70) >> 4

    if segment == 0:
        magnitude = mantissa + 8
    elif segment == 1:
        magnitude = mantissa + 0x108
    else:
        magnitude = (mantissa + 0x108) << (segment - 1)

    return magnitude if value & 0x80 else -magnitude


# One float per A-law code, scaled to [-1, 1).
ALAW_TABLE = np.array([_alaw_to_linear(b) for b in range(256)], dtype=np.float32) / 32768.0


def _interpolation_filter(taps: int = 63) -> np.ndarray:
    # Windowed-sinc low-pass at the old Nyquist frequency (4 kHz at the new
    # 16 kHz rate), gain 2 to make up for the zero stuffing.
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(n / 2) * np.blackman(taps)
    return (2 * h / h.sum()).astype(np.float32)


_FILTER = _interpolation_filter()


def alaw_decode(data: bytes) -> np.ndarray:
    """A-law bytes to float32 samples in [-1, 1)."""
    return ALAW_TABLE[np.frombuffer(data, dtype=np.uint8)]


def upsample_2x(samples: np.ndarray) -> np.ndarray:
    """Doubles the sample rate (8 kHz -> 16 kHz)."""
    stuffed = np.zeros(len(samples) * 2, dtype=np.float32)
    stuffed[::2] = samples
    return np.convolve(stuffed, _FILTER, mode='same').astype(np.float32)


def alaw_8k_to_float_16k(data: bytes) -> np.ndarray:
    """A-law 8 kHz telephone audio as 16 kHz float32, ready for whisper."""
    return upsample_2x(alaw_decode(data))
