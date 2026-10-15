"""Tests for the VMSEaaS worker parts that need no model.

Run from the repository root: .venv/bin/python -m unittest discover tests
"""

import io
import json
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vmse2kv3"))

import port_worker  # noqa: E402
from telephony import ALAW_TABLE, alaw_decode, alaw_8k_to_float_16k, upsample_2x  # noqa: E402


class TelephonyTest(unittest.TestCase):

    def test_alaw_reference_values(self):
        # G.711: 0xD5 is the smallest positive step, 0xAA the largest.
        self.assertAlmostEqual(alaw_decode(b'\xd5')[0], 8 / 32768)
        self.assertAlmostEqual(alaw_decode(b'\x55')[0], -8 / 32768)
        self.assertAlmostEqual(alaw_decode(b'\xaa')[0], 32256 / 32768)
        self.assertAlmostEqual(alaw_decode(b'\x2a')[0], -32256 / 32768)
        self.assertEqual(len(set(ALAW_TABLE.tolist())), 256)

    def test_upsampling_doubles_length_and_keeps_a_tone(self):
        # 1 kHz tone at 8 kHz, A-law-ish amplitude; after upsampling it must
        # still be a 1 kHz tone at 16 kHz (no image at 7 kHz).
        t = np.arange(8000) / 8000
        tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        out = upsample_2x(tone)

        self.assertEqual(len(out), 16000)
        spectrum = np.abs(np.fft.rfft(out[1000:-1000]))
        freqs = np.fft.rfftfreq(len(out) - 2000, 1 / 16000)
        self.assertAlmostEqual(freqs[np.argmax(spectrum)], 1000, delta=5)
        image = spectrum[np.abs(freqs - 7000) < 50].max()
        self.assertLess(image, spectrum.max() / 100)

    def test_float_output_for_alaw_input(self):
        out = alaw_8k_to_float_16k(b'\xd5' * 160)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(len(out), 320)


@dataclass
class FakeDetection:
    word: str
    p: float


class FakeDetector:
    def __init__(self, result=None, fail=False):
        self.result = result or ([], "")
        self.fail = fail
        self.audio = None

    def detect(self, audio):
        if self.fail:
            raise RuntimeError("boom")
        self.audio = audio
        return self.result


class ProtocolTest(unittest.TestCase):

    def test_messages_are_length_prefixed(self):
        out = io.BytesIO()
        port_worker.write_message(out, {"ready": True})
        data = out.getvalue()
        (length,) = struct.unpack('>I', data[:4])
        self.assertEqual(json.loads(data[4:4 + length]), {"ready": True})

        inp = io.BytesIO(struct.pack('>I', 3) + b'abc' + struct.pack('>I', 5) + b'de')
        self.assertEqual(port_worker.read_message(inp), b'abc')
        self.assertIsNone(port_worker.read_message(inp))  # truncated

    def test_handle_returns_detections_with_the_request_id(self):
        detector = FakeDetector(([FakeDetection("arsch", 0.9)], "du arsch"))
        reply = port_worker.handle(detector, struct.pack('>I', 7) + b'\xd5' * 80)

        self.assertEqual(reply["id"], 7)
        self.assertEqual(reply["detections"], [{"word": "arsch", "p": 0.9}])
        self.assertEqual(reply["transcript"], "du arsch")
        self.assertEqual(len(detector.audio), 160)

    def test_handle_reports_errors_without_dying(self):
        reply = port_worker.handle(FakeDetector(fail=True), struct.pack('>I', 3) + b'\xd5')
        self.assertEqual(reply["id"], 3)
        self.assertIn("boom", reply["error"])

        self.assertEqual(port_worker.handle(FakeDetector(), b'\x00')["error"], "request too short")


if __name__ == '__main__':
    unittest.main()
