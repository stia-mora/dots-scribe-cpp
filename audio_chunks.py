"""Bounded audio reads, silence-aware cuts and incremental UTF-8 outputs."""

import json
import queue
import re
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
from dots_scribe.schema import TranscriptionResult, _format_srt_ts

RATE = 16000
BPS = RATE * 2


def quiet_cut(data, target, search):
    """Pick a 100 ms low-energy interval before target. Return an even byte offset."""
    width = BPS // 10
    target -= target % 2
    cells = min(search, target) // width
    if cells < 2:
        return target
    start = target - cells * width
    x = np.frombuffer(data, dtype="<i2", count=cells * width // 2, offset=start)
    energies = np.mean(np.square(x.astype(np.float32).reshape(cells, -1)), axis=1)
    if not energies.any():
        return target
    # Prefer later, equally quiet windows.
    idx = cells - 1 - int(energies[::-1].argmin())
    return start + idx * width + width // 2


def chunks(stream, seconds, live=False):
    size = seconds * BPS
    window = min(4 * BPS, size // 5)
    goal = size if live else size + 2
    buf = b""
    while True:
        raw = stream.read(goal - len(buf))
        if not raw:
            if len(buf) % 2:
                raise ValueError("PCM 数据在半个采样点中断。")
            if buf:
                yield buf
            return
        buf += raw
        if len(buf) == goal:
            cut = quiet_cut(buf, size, window)
            yield buf[:cut]
            buf = buf[cut:]


def select_mic():
    listing = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-list_devices",
            "true",
            "-f",
            "dshow",
            "-i",
            "dummy",
        ],
        capture_output=True,
    )
    names = re.findall(
        r'"([^"\r\n]+)" \(audio\)', listing.stderr.decode("utf8", "replace")
    )
    if not names:
        raise RuntimeError("未发现 DirectShow 音频设备。请检查麦克风权限或使用 --pcm。")
    for i, name in enumerate(names, 1):
        print(f"{i}. {name}")
    choice = input(
        "输入编号并回车后，模型就绪时开始本地录音转写。直接回车取消。"
    ).strip()
    if not choice:
        return None
    if not choice.isdecimal() or not 1 <= int(choice) <= len(names):
        raise ValueError("设备编号无效。")
    return names[int(choice) - 1]


def buffered_mic(pipe, seconds):
    # Drain the capture pipe during inference. Never silently discard old data.
    pending = queue.Queue(maxsize=max(4, 120 // seconds))

    def pump():
        try:
            for block in chunks(pipe, seconds, live=True):
                pending.put(block, timeout=1)
        except queue.Full:
            pending.put(RuntimeError("音频积压超过缓冲容量，请改用录音文件。"))
        except Exception as exc:
            pending.put(exc)
        finally:
            pending.put(None)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        block = pending.get()
        if block is None:
            break
        if isinstance(block, Exception):
            raise block
        yield block


@contextmanager
def source(file, seconds, mic=None):
    if not file and not mic:
        import sys

        yield chunks(sys.stdin.buffer, seconds, live=True)
        return
    opts = (
        ["-f", "dshow", "-rtbufsize", "32M", "-i", "audio=" + mic]
        if mic
        else ["-nostdin", "-i", str(file)]
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        *opts,
        "-map",
        "0:a:0",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-f",
        "s16le",
        "-c:a",
        "pcm_s16le",
        "pipe:1",
    ]
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stdin=subprocess.PIPE if mic else subprocess.DEVNULL,
    )
    try:
        if mic:
            print("本地麦克风转写已启动。按回车结束并处理剩余音频。", flush=True)

            def stop():
                try:
                    input()
                except EOFError:
                    pass
                if p.poll() is None:
                    try:
                        p.stdin.write(b"q\n")
                        p.stdin.flush()
                    except (OSError, ValueError):
                        pass

            threading.Thread(target=stop, daemon=True).start()
            yield buffered_mic(p.stdout, seconds)
        else:
            yield chunks(p.stdout, seconds)
        if p.wait() != 0:
            raise RuntimeError("FFmpeg 音频输入失败。已完成的部分已保留。")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
        p.stdout.close()
        if p.stdin:
            p.stdin.close()


class Output:
    def __init__(self, folder, live, *, existing=False):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=existing)
        if (self.folder / "parts.jsonl").exists():
            raise FileExistsError(self.folder)
        from speaker_tracking import SpeakerTracker

        self.tracker = SpeakerTracker()
        self.review = 0
        self.live = live
        self.start = perf_counter()
        self.total = 0
        self.count = 0
        self.valid = True

        print("输出目录", folder, flush=True)

    def add(self, pcm, result):
        self.count += 1
        number = self.count
        offset = self.total / BPS
        self.total += len(pcm)
        stop = self.total / BPS
        self.valid &= result.strict_json_ok
        mapping, details = self.tracker.match(pcm, result.segments)
        self.review += sum(
            d["status"] in ("insufficient_solo", "uncertain_new")
            for d in details.values()
        )
        part = {
            "part": number,
            "start_s": offset,
            "end_s": stop,
            "speaker_map": mapping,
            "matching": details,
            "local_result": result.model_dump(),
        }
        with (self.folder / "parts.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(part, ensure_ascii=False) + "\n")
        print(
            f"第 {number} 段  {offset:.2f}–{stop:.2f} 秒  {len(result.segments)} 条发言",
            flush=True,
        )
        if not result.strict_json_ok:
            print("本段格式有偏差，请核对 parts.jsonl 中的原文。")
        with (self.folder / "live.txt").open("a", encoding="utf8") as f:
            for seg in result.segments:
                text = f"[{_format_srt_ts(offset + seg.start_s)}] {mapping[seg.speaker]}  {seg.text}"
                f.write(text + "\n")
                if self.live:
                    print(text, flush=True)

    def finish(self):
        if not self.count:
            raise ValueError("输入为空，请检查音轨或音频设备。")
        merged = []
        with (self.folder / "parts.jsonl").open(encoding="utf8") as f:
            for line in f:
                part = json.loads(line)
                res = TranscriptionResult.model_validate(part["local_result"])
                for seg in res.segments:
                    seg.speaker = part["speaker_map"][seg.speaker]
                    if self.count > 1:
                        seg.start_s = round(seg.start_s + part["start_s"], 4)
                        seg.end_s = round(seg.end_s + part["start_s"], 4)
                    merged.append(seg)
        if self.count > 1:
            res = TranscriptionResult(
                segments=merged,
                strict_json_ok=self.valid,
                finish_reason="stop",
                model="gguf",
            )
        res.speaker_count = len({s.speaker for s in merged})
        res.duration_s = self.total / BPS
        res.elapsed_s = round(perf_counter() - self.start, 3)
        data = res.model_dump()
        data.update(
            speaker_scope="recording",
            chunk_count=self.count,
            speaker_review_count=self.review,
        )
        if self.count > 1:
            print(
                f"整段录音共 {res.speaker_count} 个说话人编号，建议复核 {self.review} 个局部编号，详见 parts.jsonl。"
            )
        for ext, content in [
            ("json", json.dumps(data, ensure_ascii=False, indent=2)),
            ("txt", res.to_text()),
            ("srt", res.to_srt()),
            ("vtt", res.to_vtt()),
            ("rttm", res.to_rttm()),
        ]:
            (self.folder / ("result." + ext)).write_text(content, encoding="utf8")
        print(
            f"完成 {self.count} 段，共 {res.duration_s:.2f} 秒，处理耗时 {res.elapsed_s:.2f} 秒。",
            flush=True,
        )
        return data
