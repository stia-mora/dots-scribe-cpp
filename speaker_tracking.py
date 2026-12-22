"""One recording per tracker. Keep speech embeddings in RAM only."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from dots_scribe.speaker_embeddings import (
    WeSpeakerResNet34Extractor,
    collect_speaker_audio_windows,
    extract_non_overlapping_intervals,
)

RATE = 16000


@lru_cache(maxsize=1)
def extractor():
    import torch

    torch.set_num_threads(min(6, torch.get_num_threads()))
    return WeSpeakerResNet34Extractor(
        Path(__file__).resolve().parent / "models" / "wespeaker", device="cpu"
    )


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def profiles(pcm, segments):
    spans = {}
    duration = len(pcm) / (RATE * 2)
    for s in segments:
        spans.setdefault(s.speaker, []).append(
            (max(0.0, s.start_s), min(duration, s.end_s))
        )
    solo = extract_non_overlapping_intervals(spans, min_span_s=0.18)
    wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    windows = []
    lengths = {}
    groups = {}
    for name, intervals in solo.items():
        clean = []
        for a, b in intervals:
            a += 0.04
            b -= 0.04
            piece = wave[round(a * RATE) : round(b * RATE)]
            if piece.size and np.max(np.abs(piece)) > 0.001:
                clean.append((a, b))
        seconds = sum(b - a for a, b in clean)
        lengths[name] = round(seconds, 3)
        if seconds < 0.65:
            continue
        clips = collect_speaker_audio_windows(
            wave, RATE, clean, window_s=4, step_s=2, max_windows=12
        )
        if clips:
            groups[name] = slice(len(windows), len(windows) + len(clips))
            windows.extend(clips)
    vectors = {}
    if windows:
        raw = normalize(extractor().extract_waveforms(windows, batch_size=8))
        for name, group in groups.items():
            v = raw[group]
            center = normalize(v.mean(axis=0))
            if len(v) >= 4:
                # Reduce the influence of isolated turns attributed to the wrong speaker.
                keep = (v @ center) >= np.quantile(v @ center, 0.20)
                center = normalize(v[keep].mean(axis=0))
            if np.isfinite(center).all() and np.linalg.norm(center) > 0.95:
                vectors[name] = center
    return lengths, vectors


class SpeakerTracker:
    """Match local labels to one recording's running centroids, never across files."""

    def __init__(self):
        self.bank = {}
        self.next_id = 0

    def match(self, pcm, segments):
        if not segments:
            return {}, {}
        lengths, vecs = profiles(pcm, segments)
        return self.assign(lengths, vecs)

    def assign(self, lengths, vecs):
        # One speaker per column, plus a private "new speaker" alternative per row.
        old = list(self.bank)
        names = list(vecs)
        chosen = {}
        best = {}
        if old and names:
            from scipy.optimize import linear_sum_assignment

            sims = (
                np.stack([vecs[n] for n in names])
                @ np.stack([self.bank[g][0] for g in old]).T
            )
            cost = np.zeros((len(names), len(old) + len(names)), dtype=np.float64)
            for i, name in enumerate(names):
                row = sims[i]
                j = int(row.argmax())
                best[name] = float(row[j])
                # Be conservative with short speech or a near tie.
                duration = min(lengths[name], self.bank[old[j]][1])
                threshold = 0.54 if duration < 1.4 else 0.42
                other = np.partition(row, -2)[-2] if len(old) > 1 else -1.0
                if row[j] >= threshold and row[j] - other >= 0.075:
                    cost[i, j] = row[j] - threshold + 0.001
            ii, jj = linear_sum_assignment(cost, maximize=True)
            for i, j in zip(ii, jj):
                if j < len(old) and cost[i, j] > 0:
                    chosen[names[i]] = old[j]
        mapping = {}
        diagnostic = {}
        for name, duration in lengths.items():
            score = best.get(name)
            if name in chosen:
                label = chosen[name]
                status = "matched"
                # Do not allow a weak one-off match to pull a centroid off target.
                if score >= 0.50 and duration >= 1.4:
                    center, weight = self.bank[label]
                    w = min(10.0, duration)
                    self.bank[label] = (
                        normalize(center * weight + vecs[name] * w),
                        min(40.0, weight + w),
                    )
            else:
                label = f"speaker_{self.next_id}"
                self.next_id += 1
                if name not in vecs:
                    status = "insufficient_solo"
                else:
                    self.bank[label] = (vecs[name], min(10.0, duration))
                    status = (
                        "uncertain_new"
                        if score is not None and score >= 0.30
                        else "new"
                    )
            mapping[name] = label
            diagnostic[name] = dict(
                status=status,
                solo_seconds=duration,
                best_cosine=None if score is None else round(score, 4),
            )
        return mapping, diagnostic
