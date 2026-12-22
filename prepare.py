"""Fetch the pinned runtime and verify every downloaded artifact."""

import argparse
import hashlib
import os
import shutil
import subprocess
import zipfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13043/"
RUNNER = "https://github.com/stia-mora/dots-scribe-cpp/releases/download/v0.1.0/"
WEIGHTS = "https://huggingface.co/STIAMO/dots.scribe-GGUF/resolve/v0.1.0/"
SPEAKER = "https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM/resolve/837717ddb9ff5507820346191109dc79c958d614/pytorch_model.bin"
ARCHIVES = {
    "llama-b13043-bin-win-cuda-12.4-x64.zip": "a43b0335fbd77dcd1849db01d797c85069dd355114be7fc679371eab8f955cd3",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
}
EXES = {
    "decode.exe": "2a13e55350296e3364908c1e10519fba04d0c4503501f0b4473a25f34d6d0a89",
    "resident.exe": "e5bbab683cc3058f1d7a1e16f9caf9d83be4252559409cc8a51f82e61d4be16a",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, expected):
    print("Checking", path, flush=True)
    if path.is_file():
        if digest(path) == expected:
            return
        raise RuntimeError(f"Unexpected SHA-256. Move {path} aside and try again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if not tmp.is_file() or digest(tmp) != expected:
        cmd = [
            "curl.exe",
            "--fail",
            "--location",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "90",
            "--continue-at",
            "-",
            "--output",
            str(tmp),
            url,
        ]
        for attempt in range(10):
            result = subprocess.run(cmd)
            if result.returncode == 0:
                break
            if result.returncode in (33, 36) or attempt == 9:
                result.check_returncode()
            time.sleep(min(30, 2**attempt))
    if digest(tmp) != expected:
        raise RuntimeError(f"SHA-256 mismatch. Remove {tmp} before retrying.")
    tmp.replace(path)


def runtime():
    required = {
        "ggml-base.dll",
        "ggml.dll",
        "ggml-cuda.dll",
        "llama.dll",
        "libomp.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudart64_12.dll",
    }
    found = set()
    for name, sha in ARCHIVES.items():
        archive = Path(".downloads") / name
        fetch(LLAMA + name, archive, sha)
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                dll = Path(entry.filename).name
                if dll in required or (
                    dll.startswith("ggml-cpu-") and dll.endswith(".dll")
                ):
                    target = Path("bin") / dll
                    tmp = target.with_suffix(".tmp")
                    with z.open(entry) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    tmp.replace(target)
                    found.add(dll)
    if required - found or "ggml-cpu-x64.dll" not in found:
        raise RuntimeError(f"Missing DLLs: {required - found}")


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument(
        "--build", action="store_true", help="Compile native helpers with MinGW-w64 g++"
    )
    p.add_argument(
        "--runtime-only",
        action="store_true",
        help="Skip dots.scribe and WeSpeaker weights",
    )
    args = p.parse_args()
    for tool in ("curl.exe", "ffmpeg", "nvidia-smi"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool} on PATH")
    Path("bin").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    runtime()
    for name, sha in EXES.items():
        path = Path("bin") / name
        if args.build:
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-static",
                    "-s",
                    "-Wno-deprecated-declarations",
                    "-Inative/include",
                    f"native/{path.stem}.cpp",
                    "bin/llama.dll",
                    "bin/ggml.dll",
                    "bin/ggml-base.dll",
                    "-o",
                    str(path),
                ],
                check=True,
            )
        else:
            fetch(RUNNER + name, path, sha)
    if args.runtime_only:
        return
    fetch(
        SPEAKER,
        Path("models/wespeaker/pytorch_model.bin"),
        "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56",
    )
    for line in Path("SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        sha, rel = line.split(maxsplit=1)
        fetch(WEIGHTS + rel, Path(rel), sha)
    print("Ready. Use run_hot.cmd to transcribe files.")


if __name__ == "__main__":
    main()
