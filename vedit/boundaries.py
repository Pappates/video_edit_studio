"""Reel sınırları için yardımcılar: kelimeye oturtma, puanlı aday sınırlar, konu değişimi.

Neden ayrı modül: Claude sınırı segment numarasıyla verir, ama sonraki adımlar (çakışma kırpma, işaret
düzeltme, başlangıç/bitiş kontrolü) zamanı kaydırır ve kelimenin ortasına düşürebilir. Burada:

  * snap_start / snap_end: sınırı iki kelimenin arasındaki sessizliğe oturtur. Kelime kesilmez; başa en çok
    0.2 sn, sona en çok 0.4 sn pay bırakılır (Whisper bitişi erken verir), pay hiçbir zaman boşluğun
    yarısını geçmez (komşu kelime duyulmaz). OpenShorts snap_clip_to_words / video-use kesim kuralları.
  * candidates: her cümle arasını birkaç sinyalle puanlar: söylenen reel işareti, açılış ("selam
    arkadaşlar") ve kapanış ("takip etmeyi unutmayın") kalıpları, duraklama, sahne değişimi ve konu
    değişimi. Claude'a ham liste yerine puanlı ve gerekçeli adaylar gider; sezgisel bölme de kullanır.
  * topic_shift: TextTiling benzeri sözcüksel konu değişimi skoru (ek bağımlılık yok). Türkçe ekler için
    kelimelerin ilk 5 harfi kök sayılır.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .textnorm import fold, tokens

LEAD_PAD = 0.2
TRAIL_PAD = 0.4
EDGE_EPS = 0.01

# ASCII-katlanmış metinde aranır (textnorm.fold)
OPENING = re.compile(
    r"\b(?:selam(?:lar)?\s+(?:arkadaslar|millet|herkese|cocuklar|dostlar)|merhaba(?:lar)?(?:\s+(?:arkadaslar|millet))?"
    r"|herkese\s+(?:selam|merhaba)|hos\s?geldiniz|bugun\s+(?:size|sizlere|sizinle|sizlerle|burada)"
    r"|bu\s+video(?:da|muzda)|bu\s+reel(?:de|imizde)|hadi\s+baslayalim)\b")
CLOSING = re.compile(
    r"\b(?:takip\s+et(?:meyi|mey|in|)|begen(?:meyi|in)|kaydet(?:meyi|in)|paylas(?:mayi|in)|abone\s+ol"
    r"|yorum(?:lara|larda|a)\s+yaz|gorusmek\s+uzere|bir\s+sonraki\s+video(?:da)?|hoscakal(?:in)?"
    r"|gorusuruz|bye\s+bye|kendinize\s+iyi\s+bakin)\b")


# ---------------------------------------------------------------------------
# Kelimeye oturtma
# ---------------------------------------------------------------------------
def words_of(segs: list[dict]) -> list[dict]:
    """Tüm kelimeler zaman sırasıyla. Kelime bilgisi olmayan segment tek kelime sayılır."""
    out = []
    for s in segs:
        ws = s.get("words") or [{"start": s["start"], "end": s["end"], "word": s.get("text", "")}]
        out += ws
    return sorted(out, key=lambda w: w["start"])


def snap_start(words: list[dict], t: float, floor: float = float("-inf")) -> float:
    """t'den sonra başlayan ilk tam kelimenin hemen önüne oturtur. t bir kelimenin ortasındaysa o kelime
    floor'u aşmadan alınabiliyorsa dahil edilir, alınamıyorsa atlanır (yarım kelimeyle başlamaz)."""
    k = next((i for i, w in enumerate(words) if w["end"] > t + EDGE_EPS), None)
    if k is None:
        return t
    w = words[k]
    if w["start"] < t - EDGE_EPS and w["start"] - 0.05 < floor:
        k += 1                                 # kelime önceki reel'e taşıyor: onu atla
        if k >= len(words):
            return t
    prev_end = words[k - 1]["end"] if k > 0 else None
    start = words[k]["start"]
    pad = LEAD_PAD if prev_end is None else min(LEAD_PAD, max(0.0, start - prev_end) / 2)
    return round(max(floor, 0.0, start - pad), 3)


def snap_end(words: list[dict], t: float, ceil: float = float("inf")) -> float:
    """t'den önce biten son tam kelimenin hemen arkasına oturtur. t bir kelimenin ortasındaysa kelime
    ceil'i aşmadan bitirilebiliyorsa dahil edilir, edilemiyorsa çıkarılır."""
    k = next((i for i in range(len(words) - 1, -1, -1) if words[i]["start"] < t - EDGE_EPS), None)
    if k is None:
        return t
    w = words[k]
    if w["end"] > t + EDGE_EPS and w["end"] + 0.05 > ceil:
        k -= 1                                 # kelime sonraki reel'e taşıyor: onu çıkar
        if k < 0:
            return t
    next_start = words[k + 1]["start"] if k + 1 < len(words) else None
    end = words[k]["end"]
    pad = TRAIL_PAD if next_start is None else min(TRAIL_PAD, max(0.0, next_start - end) / 2)
    return round(min(ceil, end + pad), 3)


# ---------------------------------------------------------------------------
# Konu değişimi (sözcüksel TextTiling)
# ---------------------------------------------------------------------------
def _bag(seg_tokens: list[list[str]]) -> Counter:
    c: Counter = Counter()
    for toks in seg_tokens:
        c.update(t[:5] for t in toks if len(t) >= 3)
    return c


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def topic_shift(segs: list[dict], k: int = 6) -> list[float]:
    """Her segment arası (i ile i+1) için 0..1 konu değişimi skoru (len = len(segs) - 1).

    Solda ve sağda k segmentlik pencerelerin kelime-kök benzerliği hesaplanır, hafifçe yumuşatılır ve
    TextTiling'deki gibi "vadi derinliği" alınır: benzerliğin iki yanındaki tepelere göre ne kadar
    düştüğü. Derinlik en büyük derinliğe bölünerek 0..1'e çekilir."""
    n = len(segs)
    if n < 4:
        return [0.0] * max(0, n - 1)
    toks = [tokens(s.get("text", ""), drop_fillers=True) for s in segs]
    sims = []
    for i in range(n - 1):
        left = _bag(toks[max(0, i - k + 1): i + 1])
        right = _bag(toks[i + 1: i + 1 + k])
        sims.append(_cos(left, right))
    smooth = [sum(sims[max(0, i - 1): i + 2]) / len(sims[max(0, i - 1): i + 2]) for i in range(len(sims))]
    depth = []
    for i, v in enumerate(smooth):
        lp = v
        for j in range(i - 1, -1, -1):
            if smooth[j] < lp:
                break
            lp = smooth[j]
        rp = v
        for j in range(i + 1, len(smooth)):
            if smooth[j] < rp:
                break
            rp = smooth[j]
        depth.append((lp - v) + (rp - v))
    top = max(depth) if depth else 0.0
    return [round(d / top, 3) if top > 0 else 0.0 for d in depth]


# ---------------------------------------------------------------------------
# Puanlı aday sınırlar
# ---------------------------------------------------------------------------
def has_opening(text: str) -> str | None:
    m = OPENING.search(fold(text))
    return m.group(0) if m else None


def has_closing(text: str) -> str | None:
    m = CLOSING.search(fold(text))
    return m.group(0) if m else None


def candidates(segs: list[dict], scenes: list[float] | None = None, marks: list[dict] | None = None,
               min_score: float = 1.0, limit: int = 120) -> list[dict]:
    """Segment aralarını sınır olasılığına göre puanlar.

    Döner: [{"t", "before_id", "score", "why": [..]}] — zaman sırasıyla, en çok `limit` tane
    (en yüksek puanlılar). before_id: sınırdan SONRA başlayan segment (yeni reel'in olası ilk segmenti).

    Puanlar: reel işareti +3 · açılış kalıbı +1.5 · önceki 2 segmentte kapanış kalıbı +1.5 ·
    duraklama 1.5/3/6 sn → +0.5/+1/+1.5 · sahne değişimi +1 · konu değişimi skoru ≥0.5 → +skor."""
    scenes = scenes or []
    marks = marks or []
    mark_ids = {m["seg_id"] for m in marks}
    shift = topic_shift(segs)
    out = []
    for i in range(len(segs) - 1):
        a, b = segs[i], segs[i + 1]
        gap = b["start"] - a["end"]
        score, why = 0.0, []
        if b["id"] in mark_ids:
            score += 3.0
            why.append("işaret")
        op = has_opening(b.get("text", ""))
        if op:
            score += 1.5
            why.append(f"açılış '{op}'")
        cl = has_closing(a.get("text", "")) or (has_closing(segs[i - 1].get("text", "")) if i > 0 else None)
        if cl:
            score += 1.5
            why.append(f"kapanış '{cl}'")
        if gap >= 1.5:
            score += 1.5 if gap >= 6 else 1.0 if gap >= 3 else 0.5
            why.append(f"P {gap:.1f}sn")
        if any(a["end"] - 0.5 <= t <= b["start"] + 0.5 for t in scenes):
            score += 1.0
            why.append("S")
        if shift and shift[i] >= 0.5:
            score += shift[i]
            why.append(f"konu↓{shift[i]:.2f}")
        if score >= min_score:
            out.append({"t": round((a["end"] + b["start"]) / 2, 2), "before_id": b["id"],
                        "score": round(score, 2), "why": why})
    out = sorted(out, key=lambda c: -c["score"])[:limit]
    return sorted(out, key=lambda c: c["t"])


def prompt_lines(cands: list[dict]) -> str:
    if not cands:
        return "(yok)"
    return "\n".join(f"#{c['before_id']} öncesi (t={c['t']:.1f} sn) puan {c['score']:.1f}: " + " + ".join(c["why"])
                     for c in cands)
