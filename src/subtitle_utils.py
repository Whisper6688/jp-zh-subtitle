#!/usr/bin/env python3
"""SRT parsing/writing, Chinese subtitle layout rules and QC checks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

TS_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")


@dataclass
class Cue:
    idx: int
    start_ms: int
    end_ms: int
    text: str
    zh: str = ""
    flags: List[str] = field(default_factory=list)

    @property
    def dur_s(self) -> float:
        return max((self.end_ms - self.start_ms) / 1000.0, 0.001)


def _parse_ts(h, m, s, ms):
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms.ljust(3, "0")[:3])


def fmt_ts(ms: int) -> str:
    ms = max(int(ms), 0)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clean_text(text: str) -> str:
    text = text.replace("\r", "")
    text = TAG_RE.sub("", text)
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def read_srt(path: str) -> List[Cue]:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-8", "cp932", "gb18030"):
        try:
            content = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        content = raw.decode("utf-8", errors="replace")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    cues: List[Cue] = []
    for block in re.split(r"\n{2,}", content.strip()):
        lines = block.split("\n")
        if not lines:
            continue
        ts_line = None
        ts_idx = None
        for i, ln in enumerate(lines[:3]):
            if TS_RE.search(ln):
                ts_line, ts_idx = ln, i
                break
        if ts_line is None:
            continue
        m = TS_RE.search(ts_line)
        start = _parse_ts(*m.groups()[:4])
        end = _parse_ts(*m.groups()[4:])
        text = clean_text("\n".join(lines[ts_idx + 1:]))
        if not text:
            continue
        cues.append(Cue(idx=len(cues) + 1, start_ms=start, end_ms=end, text=text))
    return cues


def write_srt(cues: List[Cue], path: str, use_zh: bool = True) -> None:
    out = []
    for i, c in enumerate(cues, 1):
        text = (c.zh if use_zh and c.zh else c.text).strip()
        out.append(f"{i}\n{fmt_ts(c.start_ms)} --> {fmt_ts(c.end_ms)}\n{text}\n")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------------------
# Character width & layout rules
# ---------------------------------------------------------------------------
def char_width(ch: str) -> float:
    """Approximate display width in full-width units."""
    o = ord(ch)
    if ch in "\u3000":
        return 1.0
    if 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF:
        return 1.0
    if 0xFF01 <= o <= 0xFF60:
        return 1.0
    if ch.isascii():
        return 0.55 if ch.isalnum() else 0.35
    return 0.6


def disp_len(s: str) -> float:
    return sum(char_width(ch) for ch in s)


CJK_PUNCT = "、，。！？；：,.!?;:…—～~"
_NO_LINE_START = "、，。！？；：,.!?;:…」』）)】》〉ー～ぁぃぅぇぉっゃゅょゎァィゥェォッャュョ"


def _split_two_lines(text: str, max_chars: float) -> Optional[Tuple[str, str]]:
    """Split text into two lines, each <= max_chars when possible, preferring
    punctuation / spaces / word boundaries near the middle."""
    n = len(text)
    if n < 2:
        return None
    mid = n / 2
    best = None
    for i in range(1, n):
        left, right = text[:i], text[i:]
        lw, rw = disp_len(left), disp_len(right)
        if lw > max_chars or rw > max_chars:
            continue
        if right[0] in _NO_LINE_START:
            continue
        # score: prefer punctuation break, then balance, then no space at edges
        pen = 0.0
        if left[-1] in CJK_PUNCT:
            pen -= 2.0
        elif left[-1] == " ":
            pen -= 0.5
        pen += abs(i - mid) * 0.15
        # avoid breaking ASCII words
        if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
            pen += 5.0
        if best is None or pen < best[0]:
            best = (pen, i)
    if best is None:
        return None
    i = best[1]
    return text[:i].strip(), text[i:].strip()


def wrap_zh(text: str, max_chars: float = 18.0, max_lines: int = 2) -> List[str]:
    """Wrap Chinese text into up to max_lines lines. Returns list of lines
    (empty list if text cannot fit — caller should split the cue)."""
    text = re.sub(r"\s+", " ", text.strip())
    # subtitle convention: drop trailing full stops, keep ? ! and ellipsis
    text = re.sub(r"[。．]+$", "", text).strip()
    if not text:
        return [""]
    lines: List[str] = []
    rest = text
    while rest and len(lines) < max_lines:
        if disp_len(rest) <= max_chars:
            lines.append(rest)
            rest = ""
            break
        if len(lines) == max_lines - 1:
            return []  # cannot fit within max_lines
        two = _split_two_lines(rest, max_chars)
        if two is None:
            return []
        lines.append(two[0])
        rest = two[1]
    return lines if not rest else []


def _split_text_parts(text: str, max_chars: float) -> List[str]:
    """Split a too-long translation into <=max_chars parts at punctuation."""
    parts: List[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if disp_len(cur) >= max_chars and (ch in CJK_PUNCT or ch == " "):
            parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())
    # hard split any remaining oversized part
    out: List[str] = []
    for p in parts:
        while disp_len(p) > max_chars:
            acc = ""
            for i, ch in enumerate(p):
                acc += ch
                if disp_len(acc) >= max_chars:
                    out.append(acc)
                    p = p[i + 1:]
                    break
            else:
                break
        if p:
            out.append(p)
    return [p for p in out if p]


_SENT_RE = re.compile(r"[^。！？!?…]+[。！？!?…]*")


def _split_for_duration(zh: str, max_total: float) -> List[str]:
    """Split a too-long (in time) translation into sentences/phrases so each
    piece fits max_total chars. Returns 1 part if no reasonable split."""
    sents = [s.strip() for s in _SENT_RE.findall(zh) if s.strip()]
    if len(sents) >= 2:
        parts: List[str] = []
        for s in sents:
            if disp_len(s) > max_total:
                parts.extend(_split_text_parts(s, max_total))
            else:
                parts.append(s)
        return parts
    # no sentence boundary: split on comma/space near the middle
    if len(zh) >= 4:
        mid = len(zh) / 2
        cands = [i for i, ch in enumerate(zh) if ch in "，,、；;：: 　"] or list(range(1, len(zh)))
        i = min(cands, key=lambda k: abs(k - mid))
        lst = [zh[:i].strip(), zh[i:].strip()] if zh[:i].strip() and zh[i:].strip() else [zh]
        if len(lst) == 1:
            return [zh]
        out = []
        for x in lst:
            out.extend(_split_text_parts(x, max_total) if disp_len(x) > max_total else [x])
        return out
    return [zh]


def layout_cues(
    cues: List[Cue],
    max_chars: float = 18.0,
    max_lines: int = 2,
    max_cps: float = 9.0,
    max_dur_s: float = 7.0,
    min_dur_s: float = 0.8,
    gap_ms: int = 80,
) -> List[Cue]:
    """Apply Chinese layout rules to cues with .zh filled. May split long/lengthy
    cues into several cues (timing divided proportionally by text length)."""
    max_total = max_chars * max_lines
    result: List[Cue] = []
    for c in cues:
        zh = re.sub(r"\s+", " ", (c.zh or "").strip())
        if not zh:
            result.append(Cue(0, c.start_ms, c.end_ms, c.text, c.zh, list(c.flags)))
            continue
        need_len_split = disp_len(zh) > max_total
        need_dur_split = c.dur_s > max_dur_s
        if need_len_split:
            parts = _split_text_parts(zh, max_total)
        elif need_dur_split:
            parts = _split_for_duration(zh, max_total)
        else:
            parts = [zh]
        if len(parts) > 1:
            weights = [max(disp_len(p), 1) for p in parts]
            dur = c.end_ms - c.start_ms
            min_ms = int(min_dur_s * 1000)
            segs = [max(int(dur * w / sum(weights)), min(min_ms, dur // len(parts))) for w in weights]
            # fix rounding so total == dur
            diff = dur - sum(segs)
            if diff:
                segs[-1] += diff
            t = c.start_ms
            for p, seg in zip(parts, segs):
                result.append(Cue(0, t, t + seg, c.text, p, list(c.flags)))
                t += seg
            result[-1].end_ms = c.end_ms
        else:
            result.append(Cue(0, c.start_ms, c.end_ms, c.text, zh, list(c.flags)))

    # enforce min gap / monotonic timing, wrap lines
    for i, c in enumerate(result):
        if i > 0 and c.start_ms < result[i - 1].end_ms + gap_ms:
            result[i - 1].end_ms = max(result[i - 1].start_ms + 1, c.start_ms - gap_ms)
        if c.end_ms <= c.start_ms:
            c.end_ms = c.start_ms + int(min_dur_s * 1000)
        lines = wrap_zh(c.zh, max_chars, max_lines)
        if lines:
            c.zh = "\n".join(lines)
        else:
            c.flags.append("overflow")
            # fallback: wrap as many lines as needed (may exceed 2 lines)
            c.zh = "\n".join(_split_text_parts(c.zh, max_chars))
        # flag CPS / duration
        cps = count_chars(c.zh) / c.dur_s
        if cps > max_cps:
            c.flags.append(f"cps={cps:.1f}")
        if c.dur_s > max_dur_s:
            c.flags.append(f"dur={c.dur_s:.1f}")
        if c.dur_s < 0.5:
            c.flags.append("short")
    for i, c in enumerate(result, 1):
        c.idx = i
    return result


def count_chars(s: str) -> float:
    """Counted subtitle characters (CJK 1, ASCII 0.5), excluding newlines/spaces."""
    total = 0.0
    for ch in s:
        if ch in "\n \t":
            continue
        total += 1.0 if disp_len(ch) >= 0.9 else 0.5
    return total


KANA_RE = re.compile(r"[\u3040-\u30ff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def qc_cues(cues: List[Cue], src_cues: Optional[List[Cue]] = None) -> dict:
    issues = []
    prev_end = 0
    for i, c in enumerate(cues, 1):
        if c.start_ms < prev_end:
            issues.append({"id": i, "type": "overlap", "detail": f"{c.start_ms} < {prev_end}"})
        prev_end = max(prev_end, c.end_ms)
        if not c.zh.strip():
            issues.append({"id": i, "type": "empty", "detail": ""})
            continue
        if KANA_RE.search(c.zh):
            issues.append({"id": i, "type": "kana_residual", "detail": c.zh[:40]})
        lines = c.zh.split("\n")
        if len(lines) > 2:
            issues.append({"id": i, "type": "too_many_lines", "detail": str(len(lines))})
        for ln in lines:
            if disp_len(ln) > 20.5:
                issues.append({"id": i, "type": "line_too_long", "detail": ln[:50]})
        cps = count_chars(c.zh) / c.dur_s
        if cps > 11:
            issues.append({"id": i, "type": "too_fast", "detail": f"{cps:.1f} cps"})
        if c.dur_s > 8.5:
            issues.append({"id": i, "type": "too_long", "detail": f"{c.dur_s:.1f}s"})
        if c.end_ms <= c.start_ms:
            issues.append({"id": i, "type": "zero_duration", "detail": ""})
        for f in c.flags:
            if f in ("overflow", "untranslated", "english_leak", "kana_residual"):
                issues.append({"id": i, "type": f, "detail": c.zh[:40]})
    return {
        "cues": len(cues),
        "issues_count": len(issues),
        "issues": issues[:200],
    }


def cues_to_ass(cues: List[Cue], path: str, bilingual: bool = True) -> None:
    """Write a simple ASS with Chinese bottom and optional Japanese above."""
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ZH,Microsoft YaHei,62,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,0,2,40,40,45,1
Style: JA,Microsoft YaHei,36,&H00E0E0E0,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,40,40,45,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def ts(ms: int) -> str:
        ms = max(int(ms), 0)
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h}:{m:02d}:{s:02d}.{ms // 10:02d}"

    def esc(s: str) -> str:
        return s.replace("\\", "＼").replace("{", "｛").replace("}", "｝").replace("\n", "\\N")

    rows = []
    for c in cues:
        zh = esc(c.zh or c.text)
        if bilingual and c.text:
            ja = esc(c.text)
            rows.append(f"Dialogue: 0,{ts(c.start_ms)},{ts(c.end_ms)},ZH,,0,0,0,,{{\\fs36}}{ja}\\N{{\\fs62}}{zh}")
        else:
            rows.append(f"Dialogue: 0,{ts(c.start_ms)},{ts(c.end_ms)},ZH,,0,0,0,,{zh}")
    with open(path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write(head + "\n".join(rows) + "\n")
