"""Altyazıda özel isim düzeltme: Whisper'ın Türkçe yazdığı yabancı isimleri doğru yazıma çevirir.

Whisper Türkçe modunda yabancı isimleri kulağa göre Türkçe harflerle yazar ("Desmond Bain" → Desmond Bane,
"Rajan Rondo" → Rajon Rondo, "Scotty Peep" → Scottie Pippen, "Kılaç" → clutch). Ayrıca altyazı büyük
harfe çevrilirken Türkçe kural yabancı isimleri bozar ("KEVİN", "PİPPEN").

Claude reel'in transkriptini bir kez okur ve iki şey döner:
  * fixes: [{heard, correct}] — transkriptte geçtiği haliyle (1-4 kelime) → doğru yazım
  * foreign: büyük harfte Türkçe i→İ kuralı uygulanmayacak yabancı isim kelimeleri
Sonuç reel'de saklanır (`name_fixes`), her render'da yeniden sorulmaz. Düzeltme yalnızca altyazıya ve SRT'ye
uygulanır; asıl transkript değişmez. Kelime zamanları korunur: N kelimelik yanlış yazım M kelimeye
dönüşürse ilk kelimenin zamanı tüm aralığı kapsar.
"""
from __future__ import annotations

import copy
import re

from .claude_client import ClaudeError, call_json, text_block
from .textnorm import fold

SYSTEM = """Sen Türkçe kısa video altyazı editörüsün. Konuşma Türkçe ama içinde yabancı özel isimler (sporcular,
takımlar, markalar, film/oyun adları) ve İngilizce terimler geçiyor. Konuşmayı yazıya döken model (Whisper,
Türkçe modunda) bunları kulağa göre Türkçe harflerle yazıyor ve İngilizce terimleri küçük harfle bırakıyor
("point guard", "pg"); örnekler:
  "Desmond Bain" → "Desmond Bane", "Rajan Rondo" → "Rajon Rondo", "Scotty Peep" → "Scottie Pippen",
  "Kılaç" → "Clutch", "Leybırn" → "LeBron".

Görevin transkriptteki yanlış yazılmış özel isimleri ve yabancı terimleri bulup doğru yazımını vermek.
- Bağlamı kullan (konu, kategori, takım, dönem). Kimden bahsedildiğinden EMİN değilsen değiştirme.
- Türkçe kelimelere, Türkçeleşmiş ve doğru yazılmış kelimelere dokunma ("şutör" Türkçede yerleşikse kalsın).
- "heard" transkriptte geçtiği gibi olsun (1-4 kelime, ekleri olmadan: "Bain'in" için "Bain").
- "foreign": altyazı BÜYÜK HARFE çevrilirken Türkçe i→İ kuralı uygulanmaması gereken kelimeler — yabancı
  isimler VE İngilizce terimler, doğru yazımıyla, tek tek kelime: "Kevin", "Garnett", "Pippen", "Point",
  "Guard", "Clutch", "Rim", "Protector", "All-Star", "Rookie". Türkçe kelimeleri ve Türkçe isimleri yazma.
Yalnızca JSON döndür."""

PROMPT = """Reel: {title}{context}

Transkript:
{text}

İstenen JSON: {{"fixes": [{{"heard": "<transkriptteki yazım>", "correct": "<doğru yazım>", "confidence": <0-1>}}],
  "foreign": ["<yabancı isim kelimesi>"]}}"""

MIN_CONFIDENCE = 0.6
_SPLIT = re.compile(r"^([\w\-]+)(.*)$", re.UNICODE)


def _root(word: str) -> tuple[str, str]:
    """'Bain'in,' → ('Bain', "'in,"); 'Rondo.' → ('Rondo', '.')."""
    w = word.strip()
    m = _SPLIT.match(w)
    return (m.group(1), m.group(2)) if m else (w, "")


def _key(word: str) -> str:
    return fold(_root(word)[0])


def ask(segs: list[dict], title: str = "", context: str = "") -> dict:
    """Claude'a sorar; {"fixes": [...], "foreign": [...]} döner (geçersizler atılır). Hata ClaudeError fırlatır."""
    text = " ".join(s.get("text", "") for s in segs).strip()
    if not text:
        return {"fixes": [], "foreign": []}
    ctx = f"\nİçerik notu: {context.strip()[:400]}" if context and context.strip() else ""
    data = call_json([text_block(PROMPT.format(title=title or "(başlıksız)", context=ctx, text=text[:12000]))],
                     system=SYSTEM)
    data = data if isinstance(data, dict) else {}
    fixes = []
    for f in data.get("fixes", []) if isinstance(data.get("fixes"), list) else []:
        if not isinstance(f, dict):
            continue
        heard, correct = str(f.get("heard") or "").strip(), str(f.get("correct") or "").strip()
        try:
            conf = float(f.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.8
        if heard and correct and heard != correct and conf >= MIN_CONFIDENCE and len(heard.split()) <= 4:
            fixes.append({"heard": heard, "correct": correct})
    foreign = [str(x).strip() for x in data.get("foreign", []) if str(x).strip()] \
        if isinstance(data.get("foreign"), list) else []
    return {"fixes": fixes, "foreign": foreign[:200]}


def reel_name_fixes(segs: list[dict], reel: dict, context: str = "") -> dict:
    """Reel'in segmentleri için ask(). Claude hatasında {} döner: render düzeltmesiz yapılır ve sonuç
    saklanmadığı için bir sonraki render'da yeniden sorulur."""
    inside = [s for s in segs if s["end"] > reel["start"] and s["start"] < reel["end"]]
    try:
        return ask(inside, reel.get("title", ""), context)
    except ClaudeError:
        return {}


# Claude listelemese de büyük harfte Türkçe kural uygulanmayacak yaygın İngilizce spor terimleri
# (hiçbiri Türkçe kelime değil: "POİNT GUARD", "ROOKİE" gibi yanlış yazımları önler)
ALWAYS_FOREIGN = {"point", "guard", "forward", "clutch", "rookie", "allstar", "mvp", "nba", "playoff",
                  "playoffs", "rim", "protector", "shooter", "dunk", "assist", "rebound", "buzzer", "beater",
                  "draft", "trade", "triple", "double", "sixth", "bench", "goat", "fifa", "uefa", "premier",
                  "league", "champions", "euroleague", "lakers", "celtics", "bulls", "warriors", "spurs", "knicks"}


def foreign_keys(result: dict) -> set[str]:
    """Büyük harfte Türkçe kural uygulanmayacak kelime anahtarları (captions._name_key ile aynı biçim)."""
    out: set[str] = set(ALWAYS_FOREIGN)
    words = list(result.get("foreign") or [])
    for f in result.get("fixes") or []:
        words += f["correct"].split()
    for w in words:
        k = re.sub(r"[^\w]", "", re.split(r"[’'`]", w, 1)[0]).lower()
        if k:
            out.add(k)
    return out


def apply(transcript: dict, result: dict, span: tuple[float, float] | None = None) -> dict:
    """Düzeltmeleri transkriptin bir kopyasına uygular (yalnızca span içindeki segmentler kopyalanır)."""
    fixes = [(f["heard"].split(), f["correct"]) for f in result.get("fixes") or []]
    if not fixes:
        return transcript
    fixes.sort(key=lambda f: -len(f[0]))            # uzun eşleşme önce ("Desmond Bain" > "Bain")
    lo, hi = span or (float("-inf"), float("inf"))
    segs = []
    for s in transcript["segments"]:
        if s["end"] <= lo or s["start"] >= hi or not s.get("words"):
            segs.append(s)
            continue
        s = copy.deepcopy(s)
        s["words"] = _replace_words(s["words"], fixes)
        s["text"] = " ".join(w["word"].strip() for w in s["words"])
        segs.append(s)
    return {**transcript, "segments": segs}


def _replace_words(words: list[dict], fixes: list[tuple[list[str], str]]) -> list[dict]:
    keys = [_key(w["word"]) for w in words]
    out: list[dict] = []
    i = 0
    while i < len(words):
        hit = None
        for heard, correct in fixes:
            n = len(heard)
            if keys[i:i + n] == [fold(h) for h in heard]:
                hit = (n, correct)
                break
        if not hit:
            out.append(words[i])
            i += 1
            continue
        n, correct = hit
        span = words[i:i + n]
        tail = _root(span[-1]["word"])[1]               # son kelimenin eki/noktalaması ('in, .)
        new = correct.split()
        if len(new) == n:
            for k, w in enumerate(span):
                out.append({**w, "word": new[k] + (tail if k == n - 1 else _root(w["word"])[1])})
        else:
            out.append({**span[0], "end": span[-1]["end"], "word": correct + tail})
        i += n
    return out
