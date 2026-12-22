"""Resident local inference for audio files and chunked streams. No network service. Run from project root."""

from time import perf_counter as now

boot = now()
import argparse
import datetime
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from dots_scribe.schema import TranscriptionResult

from audio_chunks import BPS, RATE, Output, quiet_cut, select_mic, source
from transcribe import ROOT, choose, free_mib

CALLER = Path.cwd()
os.chdir(ROOT)
from accelerate import init_empty_weights
from dots_scribe.schema import parse_scribe_json

from encode import (
    AutoConfig,
    AutoProcessor,
    Prompt,
    Qwen3OmniMoeAudioEncoder,
    load_file,
    torch,
)


class LengthLimit(Exception):
    pass


class Encoder:
    def __init__(self):
        torch.set_num_threads(6)
        self.p = Prompt()
        self.p.processor = AutoProcessor.from_pretrained(
            "source", local_files_only=True
        )
        cfg = AutoConfig.from_pretrained("source", local_files_only=True).thinker_config
        self.aid = cfg.audio_token_id
        cfg.audio_config._attn_implementation = "sdpa"
        weights = load_file("models/encoder.safetensors")
        self.tok = weights.pop("thinker.model.embed_tokens.weight")
        with init_empty_weights(include_buffers=False):
            tower = Qwen3OmniMoeAudioEncoder(cfg.audio_config)
        tower.load_state_dict(weights, strict=True, assign=True)
        self.tower = tower.eval().to("cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()

    def __call__(self, pcm):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            wav = Path(tmp) / "input.wav"
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 2, RATE, 0, "NONE", ""))
                w.writeframes(pcm.ljust(BPS // 2, b"\0"))
            d, _ = self.p.build(wav)
        ids = d["input_ids"][0]
        mask = ids == self.aid
        embeds = self.tok[ids].clone()
        fm = d["feature_attention_mask"].cuda()
        feat = d["input_features"].to("cuda", dtype=torch.bfloat16)
        feat = feat.permute(0, 2, 1)[fm.bool()].permute(1, 0)
        audio = self.tower(
            feat, feature_lens=fm.sum(dim=1), return_dict=True
        ).last_hidden_state
        assert audio.shape == embeds[mask].shape and torch.isfinite(audio).all()
        embeds[mask] = audio.cpu()
        return embeds


class Local:
    def __init__(self):
        free = free_mib()
        self.cpu = max(0, 48 - math.floor((free - 3700) / 348))
        if self.cpu > 40:
            raise RuntimeError("显存不足，请释放显存。")
        print("CPU expert layers", self.cpu, flush=True)
        Path("logs").mkdir(exist_ok=True)
        self.err = open("logs/resident.log", "wb")
        self.proc = subprocess.Popen(
            ["bin/resident.exe", str(self.cpu), "6144", "1", "10"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
        )
        if self.proc.stdout.readline().strip() != b"READY":
            raise RuntimeError("加载失败，见 logs/resident.log")

    def generate(self, x):
        p = self.proc
        p.stdin.write(struct.pack("<i", len(x)))
        p.stdin.write(x.float().numpy().tobytes())
        p.stdin.flush()
        while True:
            line = p.stdout.readline().strip()
            if line == b"END 0":
                return
            if line == b"END 9":
                raise LengthLimit()
            if not line or line.startswith(b"END"):
                raise RuntimeError("解码失败或超出长度，见 logs/resident.log")
            yield int(line)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.err.close()


def infer(pcm, e, m, out, timing):
    start = now()
    if not pcm.strip(b"\0"):
        out.add(
            pcm,
            TranscriptionResult(
                duration_s=len(pcm) / BPS, finish_reason="silence", model="gguf"
            ),
        )
        return
    x = e(pcm)
    encoded = now()
    ids = []
    overflow = False
    try:
        for token in m.generate(x):
            if timing["first"] is None:
                timing["first"] = now()
            ids.append(token)
            if len(ids) % 400 == 0:
                print("已生成", len(ids), "tokens", flush=True)
    except LengthLimit:
        overflow = True
    del x
    timing["tokens"] += len(ids)
    timing["encode"] += encoded - start
    raw = e.p.processor.tokenizer.decode(ids, skip_special_tokens=True)
    res = parse_scribe_json(
        raw,
        duration_s=len(pcm) / BPS,
        elapsed_s=now() - start,
        finish_reason="length" if overflow else "stop",
        model="gguf",
    )
    if overflow or (not res.strict_json_ok and not res.segments):
        if len(pcm) < 6 * BPS:
            (out.folder / "invalid.txt").write_text(raw, encoding="utf8")
            raise ValueError("短段输出仍不完整，请检查 invalid.txt。")
        print("本段输出超出上下文或格式异常，分成两段重试。", flush=True)
        cut = quiet_cut(pcm, len(pcm) // 2, min(BPS, len(pcm) // 10))
        infer(pcm[:cut], e, m, out, timing)
        infer(pcm[cut:], e, m, out, timing)
        return
    out.add(pcm, res)


def process(file, mic, seconds, e, m):
    name = file.stem[:50] if file else ("mic" if mic else "pcm")
    base = ROOT / "output"
    folder = base / (
        "hot_gguf_" + name + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out = Output(folder, not file)
    timing = {"tokens": 0, "first": None, "encode": 0.0}
    with source(file, seconds, mic) as blocks:
        for block in blocks:
            infer(block, e, m, out, timing)
    data = out.finish()
    return dict(
        sample=file.name if file else name,
        seconds=now() - out.start,
        first_token=timing["first"] - out.start if timing["first"] else None,
        encode=timing["encode"],
        tokens=timing["tokens"],
        valid=out.valid,
        speakers=data["speaker_count"],
        output=str(folder.relative_to(ROOT)),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="常驻模型，按段转写音频")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bench", action="store_true")
    group.add_argument(
        "--pcm", action="store_true", help="标准输入，16 kHz 单声道有符号 16 位小端 PCM"
    )
    group.add_argument(
        "--mic", action="store_true", help="先选择 DirectShow 输入设备，按回车结束"
    )
    parser.add_argument(
        "--seconds", type=int, help="分段目标秒数，文件默认 90，音频流默认 15"
    )
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    live = args.pcm or args.mic
    if args.bench and not args.files:
        parser.error("--bench requires file paths")
    if live and args.files:
        parser.error("输入模式不能混用")
    seconds = args.seconds if args.seconds is not None else (15 if live else 90)
    if not 5 <= seconds <= 120:
        parser.error("每段可指定 5 至 120 秒")
    mic = select_mic() if args.mic else None
    if args.mic and not mic:
        return 0
    paths = [CALLER / Path(x) for x in args.files]
    if live:
        paths = [None]
    interactive = not paths
    print("正在加载音频编码器和转写模型 …", flush=True)
    e = Encoder()
    m = Local()
    setup = now() - boot
    print(f"模型就绪，启动 {setup:.2f} 秒。分段目标 {seconds} 秒。", flush=True)
    stats = {"startup": setup, "cpu_layers": m.cpu, "runs": []}
    failed = False
    try:
        while True:
            if interactive:
                paths = list(map(Path, choose()))
            if not paths:
                break
            for file in paths:
                try:
                    if file and not file.is_file():
                        raise ValueError(f"找不到文件 {file}")
                    row = process(file, mic, seconds, e, m)
                    if args.bench:
                        stats["runs"].append(row)
                        Path("output/benchmark.json").write_text(
                            json.dumps(stats, ensure_ascii=False, indent=2),
                            encoding="utf8",
                        )
                except (ValueError, RuntimeError, OSError) as exc:
                    print("处理失败", exc, file=sys.stderr, flush=True)
                    if args.bench or m.proc.poll() is not None:
                        raise
                    failed = True
            if not interactive:
                break
    finally:
        m.close()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
