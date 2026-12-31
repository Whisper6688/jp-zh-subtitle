#!/usr/bin/env python3
"""Japanese -> Chinese subtitle translation via a local Ollama (OpenAI-ish) server.

Features:
  - batch translation with [History] / [Glossary] / [Input] prompt (SakuraLLM style)
  - strict [id] output parsing, retries, line-by-line fallback
  - on-disk translation cache (context aware)
  - adult-content-faithful system prompt (no refusal, no softening)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from subtitle_utils import Cue, KANA_RE, LATIN_WORD_RE, read_srt, clean_text

PROMPT_VERSION = "v1"
DEFAULT_HOST = "127.0.0.1:11435"
DEFAULT_MODEL = "sakura14b"

SYSTEM_PROMPT = (
    "你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，"
    "不要擅自添加原文中没有的特殊符号，也不要擅自增加或减少换行。"
    "本次任务为成人向日文视频字幕翻译：请忠实、完整地翻译所有内容（包括性相关词汇、粗俗语、呻吟与拟声词），"
    "不得省略、弱化、审查或添加解释。只输出简体中文。"
    "对于呻吟、喘息等拟声词，用自然的中文拟声词表达（如 はぁ→哈啊、あん→嗯、んっ→嗯…）。"
    "输出格式：每个输入行对应一行输出，以 [编号] 开头，例如 [1] 译文；不要输出编号以外的任何内容。"
)


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def _http_json(url: str, payload: Optional[dict] = None, timeout: int = 300) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ollama_tags(host: str = DEFAULT_HOST) -> Optional[List[str]]:
    try:
        d = _http_json(f"http://{host}/api/tags", timeout=3)
        return [m.get("name", "") for m in d.get("models", [])]
    except Exception:
        return None


def find_ollama_exe() -> str:
    import shutil
    exe = shutil.which("ollama")
    if exe:
        return exe
    base = os.environ.get("LOCALAPPDATA", "C:/Users/Yaoxi/AppData/Local")
    for cand in (
        os.path.join(base, "Programs", "Ollama", "ollama.exe"),
        "C:/Users/Yaoxi/AppData/Local/Programs/Ollama/ollama.exe",
    ):
        if os.path.exists(cand):
            return cand
    return "ollama"


def ensure_ollama(host: str = DEFAULT_HOST, models_dir: Optional[str] = None,
                  ollama_exe: Optional[str] = None) -> None:
    """Start a project-local `ollama serve` if the endpoint is not up yet."""
    if ollama_tags(host) is not None:
        return
    ollama_exe = ollama_exe or find_ollama_exe()
    env = dict(os.environ)
    env["OLLAMA_HOST"] = host
    if models_dir:
        env["OLLAMA_MODELS"] = models_dir
    env.setdefault("OLLAMA_KEEP_ALIVE", "10m")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([ollama_exe, "serve"], env=env, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **kwargs)
    for _ in range(60):
        time.sleep(1)
        if ollama_tags(host) is not None:
            return
    raise RuntimeError(f"ollama server did not start on {host}")


def create_ollama_model(name: str, gguf_path: str, host: str = DEFAULT_HOST,
                        template: Optional[str] = None, system: Optional[str] = None) -> None:
    """Register a GGUF file as an Ollama model (uses `ollama create`)."""
    modelfile = os.path.join(os.path.dirname(gguf_path), f"Modelfile.{name}")
    with open(modelfile, "w", encoding="utf-8") as f:
        f.write(f'FROM "{gguf_path}"\n')
        if template:
            f.write(f'TEMPLATE """{template}"""\n')
        if system:
            f.write(f'SYSTEM """{system}"""\n')
    env = dict(os.environ)
    env["OLLAMA_HOST"] = host
    subprocess.run(["ollama", "create", name, "-f", modelfile], env=env, check=True)


# ---------------------------------------------------------------------------
# Glossary
# ---------------------------------------------------------------------------
def load_glossary(path: str) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#") or len(row) < 2:
                continue
            ja, zh = row[0].strip(), row[1].strip()
            if ja.lower() in ("ja", "日文", "source"):
                continue
            if ja and zh:
                rows.append((ja, zh))
    return rows


def pick_glossary(glossary: List[Tuple[str, str]], texts: List[str]) -> List[Tuple[str, str]]:
    joined = "\n".join(texts)
    picked = [g for g in glossary if g[0] in joined]
    return picked


# ---------------------------------------------------------------------------
# Prompt building / parsing
# ---------------------------------------------------------------------------
def _fmt_line(i: int, text: str) -> str:
    return f"[{i}] {text.replace(chr(10), ' ')}"


class Translator:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 glossary: Optional[List[Tuple[str, str]]] = None,
                 cache_dir: Optional[str] = None, batch_size: int = 8,
                 num_ctx: int = 4096, temperature: float = 0.3, top_p: float = 0.85,
                 repeat_penalty: float = 1.05, num_gpu: Optional[int] = None,
                 keep_alive: str = "10m", max_retries: int = 2):
        self.model = model
        self.host = host
        self.glossary = glossary or []
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.num_gpu = num_gpu
        self.keep_alive = keep_alive
        self.max_retries = max_retries
        self._cache: Dict[str, str] = {}
        self._dirty = 0
        self._load_cache()

    # -- cache ------------------------------------------------------------
    def _cache_path(self) -> Optional[str]:
        if not self.cache_dir:
            return None
        os.makedirs(self.cache_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.model)
        return os.path.join(self.cache_dir, f"{safe}.json")

    def _load_cache(self) -> None:
        p = self._cache_path()
        if p and os.path.exists(p):
            try:
                self._cache = json.load(open(p, "r", encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self, force: bool = False) -> None:
        if not self.cache_dir or (self._dirty < 5 and not force):
            return
        p = self._cache_path()
        if not p:
            return
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False)
        self._dirty = 0

    @staticmethod
    def _key(model: str, ja: str, prev_ja: str, next_ja: str) -> str:
        h = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{prev_ja}|{ja}|{next_ja}".encode("utf-8")).hexdigest()
        return h

    # -- single chat ------------------------------------------------------
    def _chat(self, user_msg: str, num_predict: int = 2048) -> str:
        options = {
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repeat_penalty": self.repeat_penalty,
            "num_predict": num_predict,
        }
        if self.num_gpu is not None:
            options["num_gpu"] = self.num_gpu
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        d = _http_json(f"http://{self.host}/api/chat", payload, timeout=600)
        return (d.get("message") or {}).get("content", "")

    # -- batch ------------------------------------------------------------
    def _build_user_msg(self, batch: List[Tuple[int, str]], history: List[Tuple[str, str]],
                        glossary: List[Tuple[str, str]]) -> str:
        parts: List[str] = []
        if history:
            parts.append("[History]")
            parts.extend(f"{ja} -> {zh}" for ja, zh in history)
        if glossary:
            parts.append("[Glossary]")
            parts.extend(f"{ja} -> {zh}" for ja, zh in glossary)
        parts.append("将下面的文本从日文翻译成简体中文：")
        parts.extend(_fmt_line(i, t) for i, t in batch)
        return "\n".join(parts)

    @staticmethod
    def _parse(out: str, expected_ids: List[int]) -> Dict[int, str]:
        res: Dict[int, str] = {}
        last: Optional[int] = None
        plain: List[str] = []
        for raw in out.replace("\r", "").split("\n"):
            line = raw.strip()
            if not line:
                continue
            m = re.match(r"^\[?(\d+)\]?[\.\:、\s]\s*(.*)$", line)
            if m and int(m.group(1)) in expected_ids:
                last = int(m.group(1))
                res[last] = m.group(2).strip()
            elif last is not None and not line.startswith(("[History]", "[Glossary]", "[Input]")):
                res[last] = (res[last] + " " + line).strip()
            elif not m:
                plain.append(line)
        if not res and len(plain) == len(expected_ids):
            # model answered with plain lines in the same order (no [id] prefix)
            for i, t in zip(expected_ids, plain):
                res[i] = t
        return {k: normalize_zh(v) for k, v in res.items() if v.strip()}

    def _translate_batch(self, batch: List[Tuple[int, str]], history: List[Tuple[str, str]],
                         glossary: List[Tuple[str, str]]) -> Dict[int, str]:
        msg = self._build_user_msg(batch, history, glossary)
        ids = [i for i, _ in batch]
        for attempt in range(self.max_retries + 1):
            try:
                out = self._chat(msg)
            except Exception as e:  # network/server error
                print(f"[translate] chat error (try {attempt+1}): {e}", file=sys.stderr)
                time.sleep(2)
                continue
            got = self._parse(out, ids)
            missing = [i for i in ids if i not in got or not got[i].strip()]
            if not missing:
                return got
            # ask only for the missing lines
            batch = [(i, t) for i, t in batch if i in missing]
            ids = missing
            msg = self._build_user_msg(batch, history, glossary) + "\n（只需翻译上面列出的行）"
        # fallback: one line at a time
        out_map: Dict[int, str] = {}
        for i, t in batch:
            try:
                o = self._chat(self._build_user_msg([(i, t)], history, []))
                got = self._parse(o, [i])
                if i in got:
                    out_map[i] = got[i]
            except Exception as e:
                print(f"[translate] line {i} failed: {e}", file=sys.stderr)
        return out_map

    # -- public -----------------------------------------------------------
    def translate_cues(self, cues: List[Cue], context_n: int = 3) -> List[Cue]:
        # Working list of items to translate (skip empties)
        todo: List[int] = [k for k, c in enumerate(cues) if c.text.strip()]
        done_zh: Dict[int, str] = {}

        # cache hits first
        need: List[int] = []
        for k in todo:
            prev_ja = cues[k - 1].text if k > 0 else ""
            next_ja = cues[k + 1].text if k + 1 < len(cues) else ""
            key = self._key(self.model, cues[k].text, prev_ja, next_ja)
            if key in self._cache:
                cues[k].zh = self._cache[key]
                done_zh[k] = cues[k].zh
            else:
                need.append(k)
        print(f"[translate] total={len(todo)} cached={len(todo)-len(need)} to_translate={len(need)}", flush=True)

        pos = 0
        while pos < len(need):
            # choose a contiguous-ish batch
            batch_idx = need[pos:pos + self.batch_size]
            pos += self.batch_size
            batch = [(n + 1, cues[k].text) for n, k in enumerate(batch_idx)]
            # local numbering 1..N inside prompt; map back
            id2k = {n + 1: k for n, k in enumerate(batch_idx)}

            # history from already translated cues just before the batch
            k0 = batch_idx[0]
            history: List[Tuple[str, str]] = []
            for j in range(max(0, k0 - context_n), k0):
                if cues[j].zh:
                    history.append((cues[j].text.replace("\n", " "), cues[j].zh.replace("\n", " ")))
            texts = [cues[k].text for k in batch_idx]
            glossary = pick_glossary(self.glossary, texts)

            got = self._translate_batch(batch, history, glossary)
            for lid, zh in got.items():
                if lid in id2k:
                    k = id2k[lid]
                    cues[k].zh = zh
                    done_zh[k] = zh
                    prev_ja = cues[k - 1].text if k > 0 else ""
                    next_ja = cues[k + 1].text if k + 1 < len(cues) else ""
                    self._cache[self._key(self.model, cues[k].text, prev_ja, next_ja)] = zh
            self._dirty += 1
            self.save_cache()
            done = sum(1 for k in need[:pos] if k in done_zh)
            print(f"[translate] {pos}/{len(need)} batches", flush=True)

        # mark leftovers
        for k in need:
            if not (cues[k].zh or "").strip():
                cues[k].zh = ""
                cues[k].flags.append("untranslated")
        # flag leaks
        for c in cues:
            if not c.zh:
                continue
            if KANA_RE.search(c.zh) and len(KANA_RE.findall(c.zh)) > 2:
                c.flags.append("kana_residual")
            src_latin = set(w.lower() for w in LATIN_WORD_RE.findall(c.text))
            zh_latin = [w for w in LATIN_WORD_RE.findall(c.zh) if w.lower() not in src_latin]
            if len(zh_latin) >= 2:
                c.flags.append("english_leak")
        return cues


def normalize_zh(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^[\"“”'「」『』]+|[\"“”'「」『』]+$", "", s).strip()
    s = re.sub(r"[ \t]+", " ", s)
    return s


def translate_srt(in_srt: str, out_srt: str, model: str = DEFAULT_MODEL,
                  host: str = DEFAULT_HOST, glossary_path: str = "",
                  cache_dir: str = "", batch_size: int = 8, num_ctx: int = 4096,
                  num_gpu: Optional[int] = None) -> List[Cue]:
    cues = read_srt(in_srt)
    tr = Translator(model=model, host=host, glossary=load_glossary(glossary_path),
                    cache_dir=cache_dir or None, batch_size=batch_size,
                    num_ctx=num_ctx, num_gpu=num_gpu)
    tr.translate_cues(cues)
    tr.save_cache(force=True)
    from subtitle_utils import write_srt
    write_srt(cues, out_srt, use_zh=True)
    return cues


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("input_srt")
    ap.add_argument("output_srt")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--glossary", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-gpu", type=int, default=None)
    a = ap.parse_args()
    translate_srt(a.input_srt, a.output_srt, a.model, a.host, a.glossary,
                  a.cache_dir, a.batch_size, a.num_ctx, a.num_gpu)
