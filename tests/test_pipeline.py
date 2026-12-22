"""Small deterministic checks without CUDA, weight downloads or real recordings."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from audio_chunks import BPS, chunks, quiet_cut
from speaker_tracking import SpeakerTracker
from prepare import fetch


class Chunks(unittest.TestCase):
    def test_no_dropped_or_duplicated_samples(self):
        pcm = b"\x02\0" * (BPS * 6 + 9)
        for live in [True, False]:
            blocks = list(chunks(io.BytesIO(pcm), 5, live))
            self.assertEqual(len(blocks), 3)
            self.assertEqual(b"".join(blocks), pcm)
            self.assertTrue(all(len(b) % 2 == 0 for b in blocks))

    def test_quiet_boundary(self):
        pcm = b"\1\0" * (BPS * 2) + b"\0" * (BPS // 2) + b"\2\0" * (BPS // 4)
        cut = quiet_cut(pcm, 5 * BPS, BPS)
        self.assertTrue(4 * BPS < cut < 4.5 * BPS)

    def test_partial_sample_rejected(self):
        with self.assertRaises(ValueError):
            list(chunks(io.BytesIO(b"\x01"), 5))


class Speakers(unittest.TestCase):
    def test_reversed_turns(self):
        tracker = SpeakerTracker()
        a, b = np.eye(2)
        times = {"x": 2.0, "y": 2.0}
        first, _ = tracker.assign(times, {"x": a, "y": b})
        second, details = tracker.assign(times, {"x": b, "y": a})
        self.assertEqual(second, {"x": first["y"], "y": first["x"]})
        self.assertEqual(details["x"]["status"], "matched")

    def test_uncertain_and_too_short(self):
        t = SpeakerTracker()
        a, b = np.eye(2)
        first, _ = t.assign({"a": 2.0, "b": 2.0}, {"a": a, "b": b})
        labels, details = t.assign({"c": 2.0, "d": 0.2}, {"c": (a + b) / np.sqrt(2)})
        self.assertFalse(set(labels.values()) & set(first.values()))
        self.assertEqual(details["c"]["status"], "uncertain_new")
        self.assertEqual(details["d"]["status"], "insufficient_solo")


class Downloads(unittest.TestCase):
    def test_corrupt_file_preserved(self):
        with TemporaryDirectory() as d, patch("prepare.subprocess.run") as run:
            p = Path(d) / "asset"
            p.write_bytes(b"old")
            with self.assertRaises(RuntimeError):
                fetch("https://example.invalid/asset", p, "0" * 64)
            run.assert_not_called()
            self.assertEqual(p.read_bytes(), b"old")
