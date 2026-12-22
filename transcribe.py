"""Local, offline dots.scribe transcription. Launch with run.cmd or the project python."""

import argparse
import datetime
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["HF_HUB_OFFLINE"] = "1"


def choose():
    from tkinter import Tk, filedialog

    app = Tk()
    app.withdraw()
    app.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="选择音频或视频文件",
        filetypes=[
            (
                "音视频",
                "*.wav *.mp3 *.m4a *.mp4 *.flac *.mov *.mkv *.aac *.ogg *.opus *.webm *.wma *.amr",
            ),
            ("所有文件", "*.*"),
        ],
    )
    app.destroy()
    return files


def free_mib():
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )


def run_part(wav, folder, cpu, threads):
    from dots_scribe.schema import parse_scribe_json
    from tokenizers import Tokenizer

    with wave.open(str(wav)) as f:
        duration = f.getnframes() / f.getframerate()
    emb = wav.with_suffix(".bin")
    start = time.monotonic()
    print("正在提取音频特征…", flush=True)
    subprocess.run([sys.executable, "encode.py", str(wav), str(emb)], check=True)
    n, rem = divmod(emb.stat().st_size, 2048 * 4)
    assert rem == 0 and n > 0
    ctx = min(
        65536, math.ceil((n + max(4096, int(duration * 22) + 2048)) / 1024) * 1024
    )
    free = free_mib()
    # Per expert layer: 348 MiB. Reserve attention/output, KV, CUDA workspace and desktop headroom.
    if cpu is None:
        cpu = max(0, 48 - math.floor((free - 2850 - ctx * 0.094) / 348))
    if not 0 <= cpu <= 48:
        raise RuntimeError("可用显存不足，请关闭其他占用显存的程序后重试。")
    print(f"可用显存 {free} MiB，CPU 处理 {cpu}/48 层专家，生成中…", flush=True)
    log = folder / "inference.log"
    tokenizer = Tokenizer.from_file("source/tokenizer.json")
    ids = []
    with log.open("wb") as err, emb.open("rb") as source:
        with subprocess.Popen(
            ["bin/decode.exe", str(cpu), str(ctx), str(n), str(threads)],
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc:
            try:
                for line in proc.stdout:
                    ids.append(int(line.strip()))
                    if len(ids) % 80 == 0:
                        print(f"\r已生成 {len(ids)} tokens", end="", flush=True)
            finally:
                if sys.exc_info()[0] is not None:
                    proc.kill()
            ret = proc.wait()
    print()
    raw = tokenizer.decode(ids, skip_special_tokens=True)
    elapsed = time.monotonic() - start
    (folder / "raw.txt").write_text(raw, encoding="utf-8")
    if ret:
        reason = (
            "上下文不足，请尝试缩短分段。" if ret == 9 else f"解码失败，退出码 {ret}。"
        )
        raise RuntimeError(f"{reason}请查看 {log}")
    result = parse_scribe_json(
        raw,
        duration_s=round(duration, 3),
        elapsed_s=round(elapsed, 2),
        finish_reason="stop",
        model="dots.scribe-local-Q4_K-Q5_K",
    )
    (folder / "result.json").write_text(result.to_json(), encoding="utf-8")
    if not result.strict_json_ok:
        if not result.segments:
            raise RuntimeError(f"输出格式异常，请检查 {folder / 'raw.txt'}")
        print("注意，模型输出经修复，请对照 raw.txt 核对。")
    for fmt, content in [
        ("txt", result.to_text()),
        ("srt", result.to_srt()),
        ("vtt", result.to_vtt()),
        ("rttm", result.to_rttm()),
    ]:
        (folder / ("result." + fmt)).write_text(content, encoding="utf-8")
    print(
        f"检测到 {result.speaker_count} 位说话人，{len(result.segments)} 条发言，用时 {elapsed:.1f} 秒。",
        flush=True,
    )
    return result


def process(file, args):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = ROOT / "output" / (file.stem[:64] + "_" + stamp)
    folder.mkdir(parents=True)
    print(f"\n文件 {file}\n结果目录 {folder}", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(file),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-f",
                "segment",
                "-segment_format",
                "wav",
                "-segment_time",
                str(args.minutes * 60),
                "-reset_timestamps",
                "1",
                str(tmp / "part%05d.wav"),
            ],
            check=True,
        )
        chunks = sorted(tmp.glob("*.wav"))
        if not chunks:
            raise RuntimeError("未读取到音频。")
        if len(chunks) > 1:
            from audio_chunks import Output

            merged = Output(folder, False, existing=True)
            offset = 0.0
        for i, wav in enumerate(chunks):
            part = folder
            if len(chunks) > 1:
                print(
                    f"分段 {i + 1}/{len(chunks)}，原录音起点 {offset:.2f} 秒。正在统一说话人编号。"
                )
                part = folder / f"part{i + 1:03d}"
                part.mkdir()
            result = run_part(wav, part, args.cpu_experts, args.threads)
            if len(chunks) > 1:
                with wave.open(str(wav)) as w:
                    merged.add(w.readframes(w.getnframes()), result)
                    offset += w.getnframes() / w.getframerate()
        if len(chunks) > 1:
            merged.finish()
            shutil.copyfile(folder / "result.txt", folder / "combined.txt")
    return folder


def main():
    parser = argparse.ArgumentParser(description="dots.scribe 本地离线转写")
    parser.add_argument("files", nargs="*")
    parser.add_argument(
        "--minutes",
        type=int,
        default=10,
        choices=range(1, 21),
        help="单段分钟数，默认 10",
    )
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument(
        "--cpu-experts",
        type=int,
        default=None,
        help="指定 CPU 承担专家的层数，默认按剩余显存计算",
    )
    args = parser.parse_args()
    files = [Path(f).resolve() for f in (args.files or choose())]
    if not files:
        return
    os.chdir(ROOT)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("找不到 FFmpeg。")
    for name in ("models/thinker.gguf", "models/encoder.safetensors", "bin/decode.exe"):
        if not Path(name).is_file():
            raise RuntimeError("缺少 " + name)
    failed = 0
    for file in files:
        try:
            dest = process(file, args)
            print("已保存到", dest)
            if not args.files and len(files) == 1:
                os.startfile(dest)
        except Exception as e:
            failed += 1
            print("处理失败", e, file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
