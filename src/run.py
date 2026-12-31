#!/usr/bin/env python3
"""jp-zh-subtitle pipeline orchestrator.

Per video:
  1. ffmpeg: extract 16 kHz mono wav in work/<hash>/
  2. WhisperJAV (ASR + anti-hallucination + VAD) -> Japanese SRT
  3. local LLM translation (Ollama/llama.cpp API) -> raw ZH
  4. Chinese subtitle layout rules -> <stem>.zh.srt (+ optional bilingual .ass)
  5. QC report -> <stem>.zh.qc.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ENV_PY = ROOT / "env" / "python.exe"
FFMPEG = ROOT / "tools" / "ffmpeg" / "ffmpeg.exe"
FFPROBE = ROOT / "tools" / "ffmpeg" / "ffprobe.exe"
WJ_EXE = ROOT / "env" / "Scripts" / "whisperjav.exe"
WJ_PKG = ROOT / "vendor" / "WhisperJAV-1.10.4"
MODELS = ROOT / "models"
CACHE = ROOT / "cache"
WORK = ROOT / "work"
LOGS = ROOT / "logs"

MEDIA_EXT = {".mp4", ".mkv", ".avi", ".wmv", ".mov", ".m4v", ".ts", ".flv",
             ".webm", ".rmvb", ".mpg", ".mpeg", ".m2ts", ".vob",
             ".wav", ".mp3", ".m4a", ".flac", ".opus", ".aac", ".ogg"}

DEFAULT_CONFIG = {
    "asr_mode": "ensemble",          # balanced | anime | ensemble | qwen06
    "sensitivity": "aggressive",
    "balanced_model_dir": str(MODELS / "asr" / "faster-whisper-large-v2"),
    "anime_whisper_dir": str(MODELS / "asr" / "anime-whisper"),
    "qwen06_dir": str(MODELS / "asr" / "Qwen3-ASR-0.6B"),
    "glossary": str(ROOT / "config" / "glossary.csv"),
    "translator": {
        "backend": "ollama",
        "model": "sakura14b",
        "host": "127.0.0.1:11435",
        "batch_size": 8,
        "num_ctx": 4096,
        "num_gpu": None,
        "temperature": 0.3,
    },
    "device": "cuda",
    "layout": {
        "max_chars": 18,
        "max_lines": 2,
        "max_cps": 9,
        "max_dur_s": 7,
        "min_dur_s": 0.8,
    },
    "bilingual_ass": True,
}


def log(msg: str, logfile: Optional[Path] = None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile:
        try:
            with open(logfile, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def project_env() -> dict:
    """Build the project-isolated environment (same as env.bat)."""
    env = dict(os.environ)
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HOME"] = str(CACHE / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(CACHE / "huggingface" / "hub")
    env["TORCH_HOME"] = str(CACHE / "torch")
    env["XDG_CACHE_HOME"] = str(CACHE)
    env["WHISPERJAV_CACHE_DIR"] = str(CACHE / "whisperjav")
    env["APPDATA"] = str(ROOT / ".appdata" / "roaming")
    env["LOCALAPPDATA"] = str(ROOT / ".appdata" / "local")
    env["TEMP"] = str(WORK / "tmp")
    env["TMP"] = str(WORK / "tmp")
    env["OLLAMA_MODELS"] = str(MODELS / "llm" / "ollama")
    env["OLLAMA_HOST"] = "127.0.0.1:11435"
    env["OLLAMA_KEEP_ALIVE"] = "10m"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["WHISPERJAV_WHISPERSEG_MODEL"] = str(MODELS / "vad" / "asmr-vad" / "model.onnx")
    env["PATH"] = os.pathsep.join([
        str(ROOT / "tools" / "ffmpeg"), str(ROOT / "env"), str(ROOT / "env" / "Scripts"),
        env.get("PATH", ""),
    ])
    return env


def load_config(path: Optional[str] = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg_file = Path(path) if path else (ROOT / "config" / "config.json")
    if cfg_file.exists():
        try:
            user = json.load(open(cfg_file, "r", encoding="utf-8"))
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except Exception as e:
            print(f"[warn] bad config {cfg_file}: {e}", file=sys.stderr)
    # resolve relative paths against the project root
    for key in ("balanced_model_dir", "anime_whisper_dir", "qwen06_dir", "glossary"):
        v = cfg.get(key)
        if v and not os.path.isabs(v):
            cfg[key] = str((ROOT / v).resolve())
    return cfg


def media_key(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:12]
    name = "".join(ch for ch in path.stem if ch.isalnum() or ch in "-_")[:24] or "video"
    return f"{name}-{h}"


def probe_media(path: Path) -> dict:
    cmd = [str(FFPROBE), "-v", "error", "-print_format", "json", "-show_format",
           "-show_streams", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr[:300]}")
    d = json.loads(out.stdout or "{}")
    streams = d.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    dur = float((d.get("format") or {}).get("duration") or 0)
    return {"duration": dur, "audio_streams": len(audio), "audio_codec": audio[0].get("codec_name") if audio else None}


def extract_audio(video: Path, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not wav.exists() or wav.stat().st_size < 1000:
        raise RuntimeError(f"ffmpeg audio extraction failed: {r.stderr[:400]}")


def run_whisperjav(wav: Path, asr_dir: Path, cfg: dict, logfile: Path) -> Path:
    """Run WhisperJAV on the wav and return the produced SRT path."""
    asr_dir.mkdir(parents=True, exist_ok=True)
    env = project_env()
    base = [str(WJ_EXE), str(wav), "--language", "japanese",
            "--output-dir", str(asr_dir), "--temp-dir", str(WORK / "tmp"),
            "--device", cfg.get("device", "cuda"), "--no-signature"]
    mode = cfg.get("asr_mode", "ensemble")
    if mode == "balanced":
        cmd = base + ["--mode", "balanced", "--sensitivity", cfg.get("sensitivity", "aggressive"),
                      "--model", cfg.get("balanced_model_dir")]
    elif mode == "anime":
        cmd = base + ["--mode", "qwen", "--qwen-generator", "anime-whisper",
                      "--qwen-model-id", cfg.get("anime_whisper_dir"),
                      "--qwen-segmenter", "whisperseg"]
    elif mode == "qwen06":
        cmd = base + ["--mode", "qwen", "--qwen-generator", "qwen3",
                      "--qwen-model-id", cfg.get("qwen06_dir"),
                      "--qwen-segmenter", "whisperseg"]
    elif mode == "ensemble":
        pass2_qwen = json.dumps({
            "generator_backend": "anime-whisper",
            "model_id": cfg.get("anime_whisper_dir"),
        }, ensure_ascii=False)
        cmd = base + ["--ensemble", "--merge-strategy", "smart_merge",
                      "--pass1-pipeline", "balanced",
                      "--pass1-model", cfg.get("balanced_model_dir"),
                      "--pass1-sensitivity", cfg.get("sensitivity", "aggressive"),
                      "--pass2-pipeline", "qwen",
                      "--pass2-sensitivity", cfg.get("sensitivity", "aggressive"),
                      "--pass2-speech-segmenter", "whisperseg",
                      "--pass2-qwen-params", pass2_qwen]
    else:
        raise ValueError(f"unknown asr_mode: {mode}")

    log(f"  [asr] {' '.join(cmd)}", logfile)
    with open(logfile, "a", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace")
        lf.write(p.stdout or "")
    if p.returncode not in (0,):
        tail = "\n".join((p.stdout or "").splitlines()[-15:])
        raise RuntimeError(f"whisperjav failed (exit {p.returncode}):\n{tail}")

    srt_candidates = sorted(asr_dir.glob("*.srt"), key=lambda x: x.stat().st_mtime)
    if not srt_candidates:
        raise RuntimeError("whisperjav produced no SRT")
    merged = [s for s in srt_candidates if ".merged." in s.name]
    pick = merged[-1] if merged else srt_candidates[-1]
    return pick


def find_media(paths: List[str]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            for f in sorted(pp.rglob("*")):
                if f.is_file() and f.suffix.lower() in MEDIA_EXT:
                    out.append(f)
        elif pp.is_file():
            out.append(pp)
        else:
            # wildcard pattern
            import glob
            for g in sorted(glob.glob(p)):
                gp = Path(g)
                if gp.is_file():
                    out.append(gp)
    seen = set()
    uniq = []
    for f in out:
        r = str(f.resolve())
        if r not in seen:
            seen.add(r)
            uniq.append(f)
    return uniq


def process_one(video: Path, args, cfg: dict, logfile: Path) -> dict:
    from subtitle_utils import (read_srt, write_srt, layout_cues, qc_cues, cues_to_ass)
    from translate import translate_srt, ensure_ollama

    t0 = time.time()
    out_dir = Path(args.out_dir) if args.out_dir else video.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    ja_out = out_dir / f"{stem}.ja.srt"
    zh_out = out_dir / f"{stem}.zh.srt"
    ass_out = out_dir / f"{stem}.zh.ass"
    qc_out = out_dir / f"{stem}.zh.qc.json"
    if zh_out.exists() and not args.force and not args.asr_only:
        log(f"skip (exists): {video.name}", logfile)
        return {"file": str(video), "status": "skipped"}

    info = probe_media(video)
    if info["audio_streams"] == 0:
        raise RuntimeError("no audio stream")
    wdir = WORK / media_key(video)
    wdir.mkdir(parents=True, exist_ok=True)
    wav = wdir / "audio.wav"
    log(f"processing: {video.name} ({info['duration']:.0f}s)", logfile)
    if not wav.exists() or args.force:
        t = time.time()
        extract_audio(video, wav)
        log(f"  [extract] {time.time()-t:.1f}s", logfile)

    asr_dir = wdir / "asr"
    ja_work = wdir / "ja.srt"
    if not ja_work.exists() or args.force or args.force_asr:
        if asr_dir.exists():
            shutil.rmtree(asr_dir, ignore_errors=True)
        t = time.time()
        src_srt = run_whisperjav(wav, asr_dir, cfg, logfile)
        shutil.copyfile(src_srt, ja_work)
        log(f"  [asr] done in {time.time()-t:.1f}s -> {src_srt.name}", logfile)
    else:
        log("  [asr] cached ja.srt", logfile)
    shutil.copyfile(ja_work, ja_out)

    result = {"file": str(video), "status": "ok", "ja": str(ja_out),
              "duration_s": round(info["duration"], 1)}

    if args.asr_only or args.skip_translate:
        result["zh"] = None
        return result

    # ---- translation ----
    tcfg = cfg.get("translator", {})
    host = args.host or tcfg.get("host", "127.0.0.1:11435")
    model = args.translator_model or tcfg.get("model", "sakura14b")
    ensure_ollama(host, str(MODELS / "llm" / "ollama"))
    t = time.time()
    zh_raw = wdir / "zh.raw.srt"
    cues = translate_srt(str(ja_work), str(zh_raw), model=model, host=host,
                         glossary_path=cfg.get("glossary", ""),
                         cache_dir=str(CACHE / "translate"),
                         batch_size=int(tcfg.get("batch_size", 8)),
                         num_ctx=int(tcfg.get("num_ctx", 4096)),
                         num_gpu=tcfg.get("num_gpu"))
    log(f"  [translate] done in {time.time()-t:.1f}s", logfile)

    # ---- layout + QC ----
    lcfg = cfg.get("layout", {})
    laid = layout_cues(cues,
                       max_chars=float(lcfg.get("max_chars", 18)),
                       max_lines=int(lcfg.get("max_lines", 2)),
                       max_cps=float(lcfg.get("max_cps", 9)),
                       max_dur_s=float(lcfg.get("max_dur_s", 7)),
                       min_dur_s=float(lcfg.get("min_dur_s", 0.8)))
    write_srt(laid, str(zh_out), use_zh=True)
    if cfg.get("bilingual_ass", True) and not args.no_ass:
        cues_to_ass(laid, str(ass_out), bilingual=True)
    qc = qc_cues(laid, cues)
    with open(qc_out, "w", encoding="utf-8") as f:
        json.dump(qc, f, ensure_ascii=False, indent=1)
    result.update({"zh": str(zh_out), "ass": str(ass_out) if ass_out.exists() else None,
                   "qc": str(qc_out), "cues": qc["cues"], "issues": qc["issues_count"],
                   "elapsed_s": round(time.time() - t0, 1)})
    log(f"  [done] {video.name}: {qc['cues']} cues, {qc['issues_count']} QC issues, "
        f"{result['elapsed_s']}s", logfile)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Japanese video -> Chinese subtitle pipeline")
    ap.add_argument("inputs", nargs="+", help="video/audio file(s), folder(s) or glob")
    ap.add_argument("--out-dir", default=None, help="output directory (default: next to video)")
    ap.add_argument("--config", default=None, help="path to config.json")
    ap.add_argument("--asr-mode", default=None,
                    choices=["balanced", "anime", "ensemble", "qwen06"])
    ap.add_argument("--device", default=None, choices=["cuda", "cpu", "auto"])
    ap.add_argument("--asr-only", action="store_true", help="stop after Japanese SRT")
    ap.add_argument("--skip-translate", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo everything")
    ap.add_argument("--force-asr", action="store_true", help="redo ASR only")
    ap.add_argument("--translator-model", default=None)
    ap.add_argument("--host", default=None, help="Ollama host (default 127.0.0.1:11435)")
    ap.add_argument("--no-ass", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="process at most N files")
    args = ap.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    logfile = LOGS / f"run-{time.strftime('%Y%m%d')}.log"
    cfg = load_config(args.config)
    if args.asr_mode:
        cfg["asr_mode"] = args.asr_mode
    if args.device:
        cfg["device"] = args.device

    files = find_media(args.inputs)
    if args.limit:
        files = files[:args.limit]
    if not files:
        print("no media files found", file=sys.stderr)
        return 2
    log(f"found {len(files)} media file(s); asr_mode={cfg['asr_mode']}", logfile)
    results = []
    failed = 0
    for i, f in enumerate(files, 1):
        log(f"=== [{i}/{len(files)}] {f}", logfile)
        try:
            res = process_one(f, args, cfg, logfile)
        except Exception as e:
            failed += 1
            log(f"  [ERROR] {f.name}: {e}", logfile)
            res = {"file": str(f), "status": "error", "error": str(e)}
        results.append(res)
    # summary
    out_summary = LOGS / f"summary-{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(out_summary, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    ok = sum(1 for r in results if r.get("status") in ("ok", "skipped"))
    log(f"finished: {ok} ok/skipped, {failed} failed; summary={out_summary}", logfile)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
