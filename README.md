# dots-scribe-cpp

[中文使用说明](README.zh-CN.md) · [Weights on Hugging Face](https://huggingface.co/STIAMO/dots.scribe-GGUF) · [Release v0.1.0](https://github.com/stia-mora/dots-scribe-cpp/releases/tag/v0.1.0)

Transcribe a recording locally with timestamps and speaker labels on Windows. This community port of [dots.scribe](https://github.com/studio-dots-ai/dots.scribe) pairs a BF16 PyTorch audio encoder with a custom mixed-precision GGUF decoder using llama.cpp. It places some MoE experts in system RAM to fit a 16 GB NVIDIA card.

**The GGUF alone cannot transcribe audio.** The runner uses the original prompts, processor, two-second time markers and BF16 prompt embeddings. It passes interleaved text and audio embeddings to the decoder. Generic GGUF chat applications lack this input path.

## Install on Windows x64

Tested on a Ryzen 9 9900X with 32 GB RAM and an RTX 5060 Ti 16 GB. Use an NVIDIA driver compatible with CUDA 12.8, a BF16-capable GPU, [uv](https://docs.astral.sh/uv/), [FFmpeg](https://ffmpeg.org/download.html), curl.exe and Git on PATH. Allow roughly 35 GB of free space including downloads and caches. Other hardware configurations are unverified.

```powershell
git clone --branch v0.1.0 https://github.com/stia-mora/dots-scribe-cpp.git
cd dots-scribe-cpp
.\setup.cmd
.\run_hot.cmd "D:\Audio\meeting.wav"
```

Setup creates a Python 3.12 environment, installs pinned packages, and downloads the two native helpers, llama.cpp and CUDA runtime archives, WeSpeaker and the [model bundle](https://huggingface.co/STIAMO/dots.scribe-GGUF/tree/v0.1.0). It checks SHA-256 hashes before using the downloads. The two model files total 21.12 GB. If you already have the bundle, copy its `models` and `source` directories here before setup. Re-run setup after a network interruption. If a hash mismatches, move the named file aside before retrying.

After setup, inference runs locally. No API key, server or original BF16 checkpoint is required. Close GPU-heavy apps before starting. Leave space for outputs and keep the page file available.

## Transcribe

| Command | Use |
| --- | --- |
| `.\run_hot.cmd` | Load once, select one or more files, then select more. Cancel the picker to unload. |
| `.\run_hot.cmd --seconds 60 "a.wav" "b.mp4"` | Process the first audio track of each file. Use 5–120 s chunks, default 90 s. |
| `.\run_hot.cmd --bench "a.wav" "a.wav"` | Record initialization, first-token and processing times in `output/benchmark.json`. The first call includes warm-up. |
| `.\run_stream.cmd --seconds 15` | Experimental DirectShow microphone mode. Choose a device, press Enter to stop. |
| `.\run.cmd --minutes 5 "a.wav"` | Non-resident mode. Reload for each 1–20 minute part, default 10. Long or dense parts can exhaust context. |

For a **binary PCM pipe**, use Command Prompt (cmd.exe). Each 15-second block is collected before inference. The last partial block is flushed at EOF.

```bat
ffmpeg -v error -i "meeting.wav" -ar 16000 -ac 1 -f s16le - | run_hot.cmd --pcm --seconds 15
```

Look in `output/` for TXT, JSON, SRT, VTT and RTTM files. Resident mode appends `live.txt` and `parts.jsonl` after each block. The merged transcript is finalized at EOF. Protect these files as you would the recording.

## Limits and verification

- Resident mode reads long recordings incrementally. Each chunk has a fresh 6,144-token context. Overlong or unparseable outputs with no recoverable segments trigger shorter retries. Final merging still needs memory proportional to transcript length.
- Speaker tracking matches non-overlapping speech embeddings within one recording. Short turns, overlapping speech and similar voices can split or merge labels. Review `insufficient_solo` and `uncertain_new` entries in `parts.jsonl`. Labels reset between recordings. There is no persistent voiceprint database.
- Streaming is chunk-based, with inference time added to capture latency. Microphone mode has a bounded buffer and has not been tested with a physical microphone. Keep a separate recording for important sessions.
- On the test PC a warmed run processed the [47.32 s AliMeeting demo](https://studio-dots-ai.github.io/dots.scribe/media/alimeeting-debate.mp3) in 16.66 s, producing 19 turns from four speakers. A separate 211.69 s composite fixture took 68.39 s in three chunks. These are individual checks, not corpus averages. Startup and initial inference are extra.

Run `.\.venv\Scripts\python.exe -m unittest discover -s tests` for CPU-only logic checks. For an end-to-end check, run `--bench` twice on the same speech file and inspect `valid`, `speakers` and the transcripts. If loading fails, see `logs/resident.log` and check free VRAM with `nvidia-smi`.

## Build and conversion

- To compile both helpers locally, install MinGW-w64 g++ and use `.\setup.cmd --build`. Use the same flag on reruns. Headers in `native/include` and downloaded DLLs target [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/releases/tag/b13043).
- Conversion is optional. In a separate checkout run `.\setup.cmd --runtime-only`, then put all 13 BF16 shards, index and processor files from [dots-studio/dots.scribe](https://modelscope.cn/models/dots-studio/dots.scribe) revision `8963daf1a472d58fe1781d9da22fd4cc9aa72823` in `source/`. Allow over 90 GB. Run `.\.venv\Scripts\python.exe convert.py` from the repository root. The converter verifies the index and shard hashes in `manifest.json` and writes to `converted/`. Use the matching processor files in `source/` alongside the pair at runtime.
- Expert gate/up use Q4_K, down uses Q5_K, attention projections, GGUF token embeddings and output use Q8_0. Routers and norms use F32. Audio and prompt embeddings remain BF16. The GGUF file-type field is a coarse Q4_K_M label. The converter defines the exact layout.

## Credits

Independent community release under [Apache-2.0](LICENSE). See [NOTICE](NOTICE), [upstream notices](THIRD_PARTY_NOTICES.md) and [llama.cpp MIT license](native/LICENSE.llama.cpp). The [WeSpeaker checkpoint](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) is downloaded separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No test recordings are distributed.
