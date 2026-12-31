# jp-zh-subtitle（字幕识别）

离线本地的**日语音频 → 简体中文字幕**流水线。面向含成人内容词汇、喘息/耳语、背景噪音、口齿不清等口语化日语音频（JAV / ASMR 等），全流程在本机运行，所有代码、环境、模型、缓存都在本目录内。

## 流水线

```
视频/音频
  └─ ffmpeg 抽取 16kHz 单声道 wav                 (work/<hash>/audio.wav)
      └─ WhisperJAV v1.10.4 (ASR + VAD + 防幻觉)   → 日文字幕 ja.srt
          └─ 本地 Ollama 翻译（Sakura 提示词风格 + 术语表 + 上下文）
              └─ 中文字幕排版（≤18全角/行、≤2行、CPS≤9、0.8~7s）
                  └─ xxx.zh.srt + xxx.zh.ass (双语) + xxx.zh.qc.json
```

### ASR 模式（`--asr-mode`）

| 模式 | 说明 | 显存 |
|---|---|---|
| `balanced` | WhisperJAV Balanced：faster-whisper **large-v2 fp16**（JAV 噪声域准确率最高）+ 内置 VAD | ~4 GB |
| `anime` | WhisperJAV ChronosJAV：**anime-whisper**（Galgame/动画语音微调，支持 NSFW 转写，少幻觉）+ WhisperSeg ASMR VAD | ~4 GB |
| `ensemble`（默认） | 先 `balanced`(large-v2) 再 `anime`(anime-whisper)，`smart_merge` 合并两遍结果 | ~4 GB（串行） |
| `qwen06` | ChronosJAV + Qwen3-ASR-0.6B（可选，模型未下载） | ~4 GB |

所有 GPU 阶段串行执行；ASR 与翻译不同时占用显存。

### 翻译

- 后端：项目内 Ollama 实例 `127.0.0.1:11435`，模型目录 `models/llm/ollama`（不污染系统 Ollama）。
- 提示词：SakuraLLM 风格（`[History]` / `[Glossary]` / `[Input]`，7~10 句一批，`[编号]` 对齐输出，解析失败重试/逐条兜底，错误英文/假名泄漏标记）。
- 译文缓存：`cache/translate/<model>.json`（按模型+原文+上下文哈希）。
- 默认模型：`sakura14b`（Sakura-14B-Qwen3-v2.0beta1 IQ4_XS，个人非商用 CC-BY-NC-SA）。也可用 `--translator-model` 切换任意本地 Ollama 模型。

## 目录结构

```
env/                 项目 Python 3.13 环境（含 torch 2.11+cu130、WhisperJAV 依赖）
env.bat / run.bat    环境变量与一键入口
src/
  run.py             主入口：批处理编排（抽取→ASR→翻译→排版→QC）
  translate.py       Ollama 翻译客户端 + Sakura 提示词批翻 + 缓存
  subtitle_utils.py  SRT 解析/写出、中文换行/CPS/时长规则、ASS 双语、QC
  pdl.py             分块并行下载器（可断点续传，支持代理 fallback）
  import_llm.py      把 GGUF 导入项目 Ollama 模型库（ollama create）
config/
  config.json        运行配置（ASR 模式、模型路径、翻译参数、排版规则）
  glossary.csv       日中术语表（ja,zh,note）
vendor/WhisperJAV-1.10.4/   WhisperJAV 源码（editable 安装，含 whisperseg 本地模型路径补丁）
tools/ffmpeg/        ffmpeg 8.1.2 + ffprobe（含 libass / x264 / x265）
models/
  asr/faster-whisper-large-v2/   large-v2 CT2 模型（2.94 GB）
  asr/anime-whisper/             anime-whisper（transformers 格式，2.89 GB）
  vad/asmr-vad/model.onnx        WhisperSeg ASMR VAD（113 MB）
  llm/                           GGUF 与项目 Ollama 模型库
cache/  work/  output/  logs/  .appdata/
```

## 使用方法

```bat
:: 单个视频（输出与视频同目录：xxx.zh.srt / xxx.ja.srt / xxx.zh.ass / xxx.zh.qc.json）
run.bat "D:\videos\movie.mp4"

:: 整个目录（递归，自动跳过已有结果）
run.bat "D:\videos" --asr-mode ensemble

:: 只出日文字幕（不翻译）
run.bat "D:\videos" --asr-only

:: 指定输出目录 / 指定翻译模型 / 强制重跑
run.bat "D:\videos" --out-dir "D:\subs" --translator-model sakura14b --force
```

常用参数：`--asr-mode balanced|anime|ensemble|qwen06`、`--device cuda|cpu`、`--out-dir`、`--force`、`--force-asr`、`--asr-only`、`--no-ass`、`--limit N`、`--config path`。

### 导入/切换翻译模型

```bat
:: 下载 GGUF 到 models/llm/ 后：
env\python.exe src\import_llm.py --gguf models\llm\sakura-14b-qwen3-v2.0beta1-iq4xs.gguf --name sakura14b
```
导入后 Ollama 会把权重复制进 `models/llm/ollama`（原 .gguf 可删除节省空间）。`config/config.json` 的 `translator.model` 设为该名字即可。

## 环境变量（env.bat 已配置）

- `HF_ENDPOINT=https://hf-mirror.com`（huggingface.co 直连不可用时的镜像）
- `HF_HOME` / `HUGGINGFACE_HUB_CACHE` / `TORCH_HOME` / `XDG_CACHE_HOME` → `cache/`
- `APPDATA` / `LOCALAPPDATA` / `TEMP` / `TMP` → `.appdata/`、`work/tmp`
- `OLLAMA_MODELS` → `models/llm/ollama`，`OLLAMA_HOST=127.0.0.1:11435`
- `WHISPERJAV_WHISPERSEG_MODEL` → `models/vad/asmr-vad/model.onnx`（vendor 补丁读取）
- `PATH` 前置 `tools/ffmpeg`、`env/Scripts`

## 已实现的关键细节

- WhisperJAV 必须加 `--no-signature`（默认会在片尾追加 `WhisperJAV x.y | Mode/Sensitivity` 字幕条）。
- ASR 本地模型通过 `--model <dir>` / `--qwen-model-id <dir>` 传入，不触发 HF 在线下载。
- 字幕排版：按长度和时长双条件切分（时长 >7s 时按句末标点/逗号切分并按字宽分配时间）；条间 ≥80ms；QC 检查重叠、空译、假名残留、英文泄漏、行宽、CPS、过长。
- 断点续跑：`work/<hash>/ja.srt` 存在即复用 ASR；译文有独立缓存；输出已存在默认跳过（`--force` 重跑）。

## 网络/下载注意事项（本机实测）

- huggingface.co 直连不可用 → 一律走 `HF_ENDPOINT=https://hf-mirror.com`；大文件下载用 `src/pdl.py`（分块 16MB、并发、`.done` 断点续传、失败 chunk 自动改走本地 Clash 代理 `http://127.0.0.1:7890`）。
- PyPI / download.pytorch.org / GitHub 可直连；GitHub 源码/Release 可经 `https://gh-proxy.com/` 前缀加速。
- CTranslate2 在 CUDA 13 环境下需要 cuBLAS 12 DLL，已从本机 Ollama 自带的 `cuda_v12` 拷贝 `cublas64_12.dll` / `cublasLt64_12.dll` 到 `env/Lib/site-packages/ctranslate2/`。

## 当前状态与实测（2026-12-31）

- 已安装：Python 3.13 env、torch 2.11.0+cu130、WhisperJAV v1.10.4（editable，vendor 补丁）、faster-whisper/CT2（GPU）、ffmpeg 8.1.2、项目 Ollama（11435）。
- 模型：`faster-whisper-large-v2`、`anime-whisper`、`WhisperSeg ASMR VAD`、`sakura14b`（Sakura-14B-Qwen3-v2.0beta1 IQ4_XS，已导入 `models/llm/ollama`，Ollama 显示约 6.8 GB 在 GPU + 其余在内存）。
- 实测（15 秒日语 TTS 样本，RTX 4070 Laptop 8GB）：
  - `balanced`（large-v2）GPU ASR：~16 s（含首次模型加载）；`anime`（anime-whisper）：~40 s；`ensemble` 两遍合并：~50 s；
  - 翻译 4~5 条字幕（Sakura-14B，含首次加载）：~22 s；qwen2.5:14b（本机已有 Ollama 模型）~7~12 s。
  - 离线模式（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`）ensemble ASR 复测通过。
- 已验证：`run.bat`、`--out-dir`、日文/空格文件名、ASR 缓存、译文缓存、跳过已有输出、双语 ASS、QC 报告。

## 许可提示

- WhisperJAV：MIT；anime-whisper：MIT；faster-whisper large-v2（Whisper）：MIT；Qwen3-ASR：Apache-2.0；WhisperSeg ASMR VAD：MIT。
- Sakura-14B 系列：CC-BY-NC-SA 4.0（仅限个人非商用）。
