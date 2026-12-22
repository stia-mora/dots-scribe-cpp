# dots-scribe-cpp 中文指南

[English](README.md) · [Hugging Face 权重](https://huggingface.co/STIAMO/dots.scribe-GGUF) · [下载 v0.1.0](https://github.com/stia-mora/dots-scribe-cpp/releases/tag/v0.1.0)

在 Windows 上离线转写录音，输出带时间戳和说话人编号的文字稿与字幕。这个社区版本用 PyTorch 处理音频，用 llama.cpp 解码文字，一部分专家层放到系统内存。本机测试环境为 RTX 5060 Ti 16 GB、32 GB 内存、Ryzen 9 9900X，其他配置尚未验证。

**需要配套程序和两个权重文件。** 单独把 `thinker.gguf` 拖进聊天软件无法转写。程序还要用 BF16 编码器、原始提示词向量和每两秒的时间标记，将音频与文字向量交错送入解码器。

## 首次安装

使用 Windows x64、支持 BF16 的 NVIDIA 显卡和兼容 CUDA 12.8 的驱动。安装 [uv](https://docs.astral.sh/uv/)、[FFmpeg](https://ffmpeg.org/download.html) 和 Git，确保终端能运行 `uv`、`ffmpeg`、`curl.exe` 和 `nvidia-smi`。建议预留约 35 GB 磁盘空间，含安装缓存。

```powershell
git clone --branch v0.1.0 https://github.com/stia-mora/dots-scribe-cpp.git
cd dots-scribe-cpp
.\setup.cmd
.\run_hot.cmd
```

安装脚本会创建 Python 3.12 环境，下载依赖、解码程序、运行库、说话人模型和约 21.12 GB 的主权重，并校验文件。网络中断后可重跑安装脚本。如果已有 Hugging Face 上的完整权重包，先把 `models` 和 `source` 两个文件夹复制到本目录。转写过程离线运行，无需原始 63 GB 权重。

## 常用操作

- **批量转写**　双击 `run_hot.cmd`，等待就绪后选择文件。完成后可以继续选文件，取消选择即释放模型。也可以在终端输入 `.\run_hot.cmd "D:\录音\会议.wav" "D:\录音\访谈.mp4"`。
- **长录音**　默认约 90 秒一段，尽量在靠近段尾的低能量处切分。用 `.\run_hot.cmd --seconds 60 "会议.wav"` 改成约一分钟。范围为 5–120 秒，限制作用于每段。整份录音时长受处理时间、内存和磁盘限制。
- **麦克风**　运行 `.\run_stream.cmd` 后选择设备，回车结束。默认收满约 15 秒才开始推理，延迟还包括计算用时。缓冲区有限，实体麦克风尚未实测，重要会议请另行录音。
- **普通模式**　`.\run.cmd --minutes 5 "会议.wav"` 每段重新加载，默认每段 10 分钟，范围 1–20 分钟。密集对话超出上下文时请缩短分段。
- **测速**　`.\run_hot.cmd --bench "会议.wav" "会议.wav"`。在 `output/benchmark.json` 查看启动、首个标记和每次处理耗时。第一次推理包含预热。

用 Windows **命令提示符 cmd.exe** 测试分块转写，输入为 16 kHz 单声道、有符号 16 位小端 PCM。结束输入时会处理最后不足一段的音频。

```bat
ffmpeg -v error -i "meeting.wav" -ar 16000 -ac 1 -f s16le - | run_hot.cmd --pcm --seconds 15
```

## 如何复核结果

在 `output` 中查看 TXT、JSON、SRT、VTT 和 RTTM。常驻模式每完成一段就追加 `live.txt` 与 `parts.jsonl`，最后合并整份结果。字幕、文字稿及日志可能包含敏感内容，请妥善保存。

程序从不重叠的发言中提取声音特征，对同一录音的跨段编号做一对一匹配。新录音会重新编号，不保存跨文件声纹库。短发言、叠讲和相似声线可能误配。建议在 `parts.jsonl` 中复核标为 `insufficient_solo` 或 `uncertain_new` 的发言，对照 `speaker_map` 查看局部编号和全局编号的关系。

本机预热后，47.32 秒的 [AliMeeting 四人会议片段](https://studio-dots-ai.github.io/dots.scribe/media/alimeeting-debate.mp3) 用时 16.66 秒，输出 4 位说话人、19 段发言。另一次 211.69 秒拼接录音分为 3 段，处理用时 68.39 秒。两项均为单次样例，不代表通用速度或准确率。

启动失败请查看 `logs/resident.log`，用 `nvidia-smi` 检查空闲显存。需要从源码构建或重新量化时，参见[构建说明](README.md#build-and-conversion)。本项目是独立社区移植，来源和许可见 [NOTICE](NOTICE)。
