#!/usr/bin/env python3
"""Register a local GGUF file as an Ollama model inside the project's model store.

Usage:
    python src/import_llm.py --gguf models/llm/sakura-14b-qwen3-v2.0beta1-iq4xs.gguf --name sakura14b

The Ollama server (127.0.0.1:11435, OLLAMA_MODELS=<project>/models/llm/ollama)
is started automatically if needed. `ollama create` copies the GGUF into the
project-local Ollama blob store; the original .gguf can be deleted afterwards
to save disk space (the script does not delete it automatically).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from translate import ensure_ollama, ollama_tags  # noqa: E402

HOST = "127.0.0.1:11435"
MODELS_DIR = ROOT / "models" / "llm" / "ollama"

# ChatML template (Qwen2.5/Qwen3 family). Qwen3 thinking is disabled per request
# in the prompt when needed; Sakura models answer directly.
CHATML_TEMPLATE = (
    "{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
    "{{- range .Messages }}{{ if eq .Role \"user\" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n"
    "{{ else if eq .Role \"assistant\" }}<|im_start|>assistant\n{{ .Content }}<|im_end|>\n{{ end }}{{ end }}"
    "<|im_start|>assistant\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--name", default="sakura14b")
    ap.add_argument("--template", default=None, help="override chat template (default: ChatML)")
    ap.add_argument("--no-template", action="store_true", help="let Ollama use the GGUF template")
    ap.add_argument("--keep-alive-models", action="store_true")
    a = ap.parse_args()

    gguf = Path(a.gguf).resolve()
    if not gguf.exists():
        print(f"GGUF not found: {gguf}", file=sys.stderr)
        return 2
    ensure_ollama(HOST, str(MODELS_DIR), ollama_exe="ollama")

    mf = gguf.parent / f"Modelfile.{a.name}"
    lines = [f'FROM "{gguf}"']
    if not a.no_template:
        tpl = a.template or CHATML_TEMPLATE
        lines.append(f'TEMPLATE """{tpl}"""')
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")

    env = dict(os.environ)
    env["OLLAMA_HOST"] = HOST
    env["OLLAMA_MODELS"] = str(MODELS_DIR)
    print(f"[import_llm] ollama create {a.name} <- {gguf.name}", flush=True)
    r = subprocess.run(["ollama", "create", a.name, "-f", str(mf)], env=env)
    if r.returncode != 0:
        print("ollama create failed", file=sys.stderr)
        return r.returncode
    print("[import_llm] models:", ollama_tags(HOST), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
