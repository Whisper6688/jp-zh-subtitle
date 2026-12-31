@echo off
REM ============================================================
REM  Project environment for jp-zh-subtitle (single-folder setup)
REM  Usage:  call env.bat   (from cmd / run.bat)
REM ============================================================
for %%I in ("%~dp0.") do set "PROJECT_ROOT=%%~fI"

set "PATH=%PROJECT_ROOT%\tools\ffmpeg;%PROJECT_ROOT%\tools\llama;%PROJECT_ROOT%\env;%PROJECT_ROOT%\env\Scripts;%PATH%"

REM --- keep all caches/data inside the project folder ---
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HOME=%PROJECT_ROOT%\cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%PROJECT_ROOT%\cache\huggingface\hub"
set "TORCH_HOME=%PROJECT_ROOT%\cache\torch"
set "XDG_CACHE_HOME=%PROJECT_ROOT%\cache"
set "WHISPERJAV_CACHE_DIR=%PROJECT_ROOT%\cache\whisperjav"
set "APPDATA=%PROJECT_ROOT%\.appdata\roaming"
set "LOCALAPPDATA=%PROJECT_ROOT%\.appdata\local"
set "TEMP=%PROJECT_ROOT%\work\tmp"
set "TMP=%PROJECT_ROOT%\work\tmp"

REM --- local translation server (Ollama, project-local models dir) ---
set "OLLAMA_MODELS=%PROJECT_ROOT%\models\llm\ollama"
set "OLLAMA_HOST=127.0.0.1:11435"
set "OLLAMA_KEEP_ALIVE=5m"

set "CUDA_VISIBLE_DEVICES=0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%PROJECT_ROOT%\src;%PYTHONPATH%"
